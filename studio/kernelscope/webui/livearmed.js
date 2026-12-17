"use strict";
// Live edit's armed modes: what fires after a clean build, the trace, verify,
// and the working copy's texts (liveedit.js assembles the parts).
globalThis.LiveParts = globalThis.LiveParts || {};
// The step words (multi-perf): "time, ktime → ncu" is [time, ktime, profile]; others drop. Pure.
LiveParts.queueSteps = function (text, modes) {
  const t = String(text == null ? "" : text).toLowerCase()
    .replace(/sass[\s_-]*trace/g, "sass_trace").replace(/cuda[\s_-]*trace/g, "trace")
    .replace(/warp[\s_-]*timeline/g, "ktime").replace(/ncu[\s_-]*profile/g, "profile");
  const alias = { ncu: "profile", timeline: "ktime", sasstrace: "sass_trace" };
  const out = [];
  t.split(/[^a-z_]+/).forEach((w) => {
    const v = alias[w] || w;
    if ((modes || []).indexOf(v) >= 0 && out.length < 8) out.push(v);
  });
  return out;
};
// The step chains and their names: "perf" runs perf.steps in order, "all" every capture this serve offers.
LiveParts.CHAINS = { perf: "multi-perf", all: "everything" };
LiveParts.isChain = (m) => Object.prototype.hasOwnProperty.call(LiveParts.CHAINS, m);
// A chain step's words on its busy line, as the chains' hovers name them (launchpaint.js qWord).
LiveParts.STEP_WORDS = { run: "run", time: "perf", power: "power", ktime: "Warp timeline", trace: "CUDA trace",
                         sass_trace: "SASS trace", profile: "NCU profile" };
LiveParts.modeLabel = m => ({run: "Run", time: "Timing", trace: "Trace", ktime: "Warp timeline",
  profile: "Profile", sass_trace: "SASS trace", power: "Power"}[m] || LiveParts.CHAINS[m] || "Capture");
// Everything's steps: each autorun mode the serve offers but plain run, which time runs and times, and power (time
// with power, clocks and throttling, the Overview's [power]) after time where `power` says the server captures it. Pure.
LiveParts.allSteps = (modes, power) => {
  const out = (modes || []).filter(m => m !== "run"), at = out.indexOf("time");
  if (power && at >= 0) out.splice(at + 1, 0, "power");
  return out;
};
// A build whose inline SASS patch the serve refused (`p`, the patch reply, S.DOC.inlineError) fails its loop record
// with the reply's words, its refusal code and its fix, so the pair state can say which refusal it was: the specific
// code (detail.code) when the engine gave one, else the stage's (sassref.html lists both). Pure.
LiveParts.patchFailed = (build, p) => {
  build.ok = false;
  build.error = (p && p.error) || "The inline SASS patch failed.";
  build.diagnostics = p ? p.diagnostics : undefined;
  const inner = p && p.detail && typeof p.detail === "object" ? p.detail.code : null;
  const code = typeof inner === "string" && inner ? inner : p && p.code;
  if (typeof code === "string" && code) build.code = code;
  if (p && typeof p.hint === "string" && p.hint) build.hint = p.hint;
};
// A build whose inline SASS patch landed (`f`: the patch reply's facts, liveinline.js keeps them on the build's
// operation) keeps the engine's warnings and the marker of a schedule nothing verified (a forced build,
// docs/design/UNVERIFIED_SCHEDULE.md), so the pair state can say them. Only what the reply has. Pure.
LiveParts.patchLanded = (build, f) => {
  if (!build || build.ok !== true || !f || typeof f !== "object") return;
  const ws = Array.isArray(f.warnings) ? f.warnings.filter((w) => typeof w === "string" && w.trim()) : [];
  // pairloop.js buildDigest keeps what an agent reads of them
  if (ws.length) build.warnings = ws;
  if (f.unverified_schedule) build.unverified_schedule = true;
};
// A build-first press's own keys (launchrun.js stepOf: a Power capture's, a Run alone's compare) laid over the launch
// bag its fire builds from the panel. A step that runs alone (compare: null) and names no input sets of its own takes
// the fire's input sets away with the compare: they belong to the compare it turned off, the serve refuses
// input_checks without one, and a press that runs alone so sends the same with or without a build. Returns `launch`.
LiveParts.stepInto = function stepInto(launch, step) {
  if (!launch || !step) return launch;
  Object.assign(launch, step);
  if ("compare" in step && step.compare == null && !("input_checks" in step)) delete launch.input_checks;
  return launch;
};
LiveParts.armed = function (S, T) {
  const { $, AUTORUN_MODES, armedNow, artifactLoadOptions, buildOwned, cancelAuto, cancelLink,
    computeDirty, documentCurrent, esc, finishOp, foldHtml, inlineArtifactOk,
    inlineSassPatch, lastRec, paintButtons, renderOpError, renderUnreachable, runnable, sameSubject,
    sanitizeName, setStatus, sharedNow, shotLive, startTick, stopTick } = T;

  // The loop record: a build and the steps after it, announced once as `kscope:loop` where
  // the chain ends. Opened at the build's hand-off, before any fire can end it.
  const plain = (html) => {
    const s = String(html == null ? "" : html);
    if (typeof DOMParser === "function")
      return (new DOMParser().parseFromString(s, "text/html").body.textContent || "").replace(/\s+/g, " ").trim();
    return s.replace(/<[^>]*>/g, "").replace(/\s+/g, " ").trim();
  };
  const statusText = () => {
    const el = typeof document !== "undefined" && document.getElementById("edStatus");
    return el ? String(el.textContent || "").replace(/\s+/g, " ").trim().slice(0, 600) : "";
  };
  function buildSummary(p) {
    if (!p || typeof p !== "object") return { ok: false, error: "no reply" };
    const o = { ok: p.ok === true && !p.stale };
    if (p.diagnostics) o.diagnostics = p.diagnostics;
    // (adopted: go's add, whose saved build the page loaded, livebuild.js)
    const keys = ["stale", "stage", "code", "error", "verified", "identical", "elapsed_ms", "artifact", "version_id",
                  "adopted", "cluster_dims_warning"];
    keys.forEach((k) => {
      if (p[k] != null && typeof p[k] !== "object") o[k] = p[k];
    });
    if (typeof p.stderr === "string" && p.stderr) o.stderr = p.stderr.slice(-16000);
    if (Array.isArray(p.kernels))
      o.kernels = p.kernels.slice(0, 16).map((k) => {
        const r = {};
        ["function", "registers", "reg_cap", "shared_bytes", "local_bytes", "stack_bytes"].forEach((f) => {
          if (k && k[f] != null && typeof k[f] !== "object") r[f] = k[f];
        });
        return r;
      });
    return o;
  }
  // One step's outcome: ok, or why not. `skipped` is the fire's own sentence when it sent nothing.
  function stepSummary(step, res, skipped) {
    const o = { step, ok: false };
    if (skipped) { o.why = plain(skipped); return o; }
    if (!res) { o.why = "it did not start (busy or not ready)"; return o; }
    const p = (res.payload && typeof res.payload === "object") ? res.payload : {};
    if (res.line) o.line = plain(res.line);
    const b = p.benchmark || (p.patched && p.patched.benchmark);
    if (b && typeof b.median_us === "number") o.median_us = b.median_us;
    ["run_id", "capture_id", "profile_id", "trace_id"].forEach((k) => {
      if (p[k] != null && typeof p[k] !== "object") o[k] = p[k];
    });
    if (p.summary && typeof p.summary.headline === "string") o.headline = p.summary.headline;
    const ev = p.expected_verdict, v = p.verdict;
    // A block trace's one verdict per kernel (trace.trace_verdict, docs/INLINE_SASS.md §15): "differs" fails the
    // step, and "not compared" leaves it neither ok nor failed.
    const verdicts = step === "trace" ? (p.kernels || []).filter(k => k && k.scope === "block").map(k => k.verdict)
      : [];
    const differ = verdicts.some(x => x && x.outcome === "differs");
    const unc = verdicts.find(x => x && x.outcome === "not_compared");
    if (step === "trace" && !o.line) o.line = statusText();
    if (res.stale) o.why = "the kernel changed while it ran";
    else if (p.ok !== true) o.why = String(p.error || p.code || p.stage || "failed");
    else if ((ev && ev.pass === false) || (v && v.pass === false)) o.why = "outputs rejected";
    else if (differ) o.why = "the __sass__ block's values differ from its else reference";
    else if (unc) {
      o.ok = null; o.why = plain(unc.text || "not compared");
      if (unc.why) o.reference_why = plain(unc.why);         // which blocks have no else
    }
    else o.ok = true;
    return o;
  }
  // The kernel and the build's dispatch number are taken here: a loop that ends after a switch still names its own, so
  // a build names the document it built (its record opens once it ended, when the page may show another kernel), and
  // the pair waiting for it gets its answer (pairloop.js onLoop).
  function loopOpen(p, owner) {
    S.loopsOpen = (S.loopsOpen || 0) + 1;      // LiveEdit.loopOpen: a build's steps are still to come
    const kernel = [owner?.document?.name, S.DOC.name].find(n => typeof n === "string");
    return { build: p === null ? null : buildSummary(p), steps: [], ended: false,
             endResultWork: S.beginResultWork?.(owner),
             onSettled: owner?.onSettled, owner: owner || null,
             kernel: kernel ?? null,
             seq: owner && Number.isInteger(owner.seq) ? owner.seq : null };
  }
  function loopStep(rec, step, res, skipped) {
    if (rec && !rec.ended) rec.steps.push(stepSummary(step, res, skipped));
  }
  function loopEnd(rec, stopped) {
    if (!rec || rec.ended) return;
    rec.ended = true;
    rec.endResultWork?.();
    // the build's own patch has landed by now (every path ends the record after it): its facts join the build
    LiveParts.patchLanded(rec.build, rec.owner && rec.owner.patchFacts);
    S.loopsOpen = Math.max(0, (S.loopsOpen || 0) - 1);
    rec.onSettled?.();
    const detail = { kernel: rec.kernel, seq: rec.seq, build: rec.build,
                     steps: rec.steps, stopped: stopped ? plain(stopped) : null, status: statusText() };
    if (rec.req) detail.req = rec.req;        // the agent's request id the chain ran under (queueNow)
    if (typeof document !== "undefined" && typeof CustomEvent === "function")
      document.dispatchEvent(new CustomEvent("kscope:loop", { detail }));
  }

  // The loop hooks ride S: the other parts (and the tests that run one function alone) call them only when present.
  S.lh = { open: loopOpen, step: loopStep, end: loopEnd };

  // Why this deployment takes no NCU profile, or null: the Profile tab's own signal (Boundary.profileUnavailable).
  const noNcu = () => {
    try {
      const B = globalThis.Boundary, why = B && typeof B.profileUnavailable === "function" ? B.profileUnavailable() : null;
      return typeof why === "string" && why.trim() ? why.trim() : null;
    } catch (e) { return null; }
  };
  // Why this server takes no power capture, or null: the Overview's [power] greys on the same capability.
  const noPower = () => {
    try { return typeof UICaps === "object" && UICaps.has("phased_timing.schema") ? null : "this server has no phased timing"; }
    catch (e) { return "this server has no phased timing"; }
  };
  // A chain's own steps, multi-perf's (perf.steps) or everything's (`mode` "all"). A trigger's own list is not this.
  const chainSteps = (mode) => (mode === "all" ? LiveParts.allSteps(AUTORUN_MODES, !noPower()) : LiveParts.queueSteps(
    (typeof KSettings === "object" && KSettings.get) ? KSettings.get("perf.steps") : "", AUTORUN_MODES));
  // ...where NCU rides only where the deployment profiles.
  const queueSetting = (mode) => {
    const steps = chainSteps(mode);
    return noNcu() ? steps.filter(m => m !== "profile") : steps;
  };
  // The hovers' lines for what the chain leaves out here: NCU where this deployment drops it, and everything's power.
  const queueNote = (mode) => {
    const why = noNcu(), pw = mode === "all" && AUTORUN_MODES.indexOf("time") >= 0 ? noPower() : null;
    return [why && chainSteps(mode).indexOf("profile") >= 0 ? "No NCU profile here: " + why : "",
            pw ? "No power capture here: " + pw : ""].filter(Boolean).join("\n");
  };
  // The boundary probe's answer, when none has come yet (Boundary.state().configured stays null until one lands): all
  // perf's NCU step waits for it, at most PROBE_WAIT_MS, so it never decides on the absence of an answer.
  const PROBE_WAIT_MS = 20000;
  const probeKnown = () => {
    const B = globalThis.Boundary;
    try { return !(B && typeof B.state === "function") || B.state().configured !== null; }
    catch (e) { return true; }
  };
  // `stop`: the press was cancelled, which ends the wait too.
  function probeAnswered(stop) {
    const over = () => probeKnown() || !!(stop && stop());
    if (over() || typeof document === "undefined") return Promise.resolve();
    return new Promise((done) => {
      const end = () => {
        clearTimeout(t);
        document.removeEventListener("kscope:boundary-probe", on);
        document.removeEventListener("kscope:press-cancel", on);
        done();
      };
      const on = () => { if (over()) end(); };
      const t = setTimeout(end, PROBE_WAIT_MS);
      document.addEventListener("kscope:boundary-probe", on);
      document.addEventListener("kscope:press-cancel", on);
    });
  }
  // The presses a person cancelled on the page, by cancel id (launchpane.js cancelChain, launchrun.js cancelInflight): a
  // chain's step or a build-first fire that waits to be sent is then never sent, whatever it waits for.
  const CANCELLED = new Set();
  const pressCancelled = (id) => typeof id === "string" && !!id && CANCELLED.has(id);
  // on S, which the tests that run fireArmedInner alone give it
  S.pressCancelled = pressCancelled;
  if (typeof document !== "undefined" && document.addEventListener)
    document.addEventListener("kscope:press-cancel", (ev) => {
      const id = ev && ev.detail ? ev.detail.cid : null;
      if (typeof id !== "string" || !id) return;
      CANCELLED.add(id);
      if (CANCELLED.size > 64) CANCELLED.delete(CANCELLED.values().next().value);
    });
  // Multi-perf's own NCU step where this deployment profiles nothing goes quietly, however late that is known: the probe
  // said so during the step's waits (fireArmedInner's NCU_OFF), or the serve refused the profile itself.
  const NCU_OFF = "ncu-off";
  function ncuOff() {
    if (S.fireOutcome === NCU_OFF) return noNcu() || "no Nsight Compute here";
    const p = S.fireOutcome === "dispatched" && S.fireResult ? S.fireResult.payload : null;
    return p && p.code === "profiling_unavailable" ? String(p.error || "no Nsight Compute here") : null;
  }
  // `kscope:queue` announces a chain's state (multi-perf's or everything's, whose Overview button paints from it):
  // {state: running|done|stopped, at, steps, why}, and `skipped` (why
  // NCU went) when it did.
  function announceQueue(q) {
    if (S.queue !== q) return;            // a newer queue owns the button now
    if (typeof document !== "undefined" && typeof CustomEvent === "function")
      document.dispatchEvent(new CustomEvent("kscope:queue", { detail: Object.assign({}, q) }));
  }
  // The steps in order through the armed fire's own gates; the first that fails or is skipped stops the rest.
  // `own`: the chain's own list (perf.steps, or everything's), not a trigger's, so its NCU step goes if the probe says
  // none mid-run. `mode`: the chain, "perf" or "all".
  async function runQueue(steps, shot, rec, own, mode, firstHold, progressStartedAt) {
    const chain = mode === "all" ? "all" : "perf", name = LiveParts.CHAINS[chain];
    if (!steps.length) {
      const note = own ? queueNote(chain) : "";
      const where = chain === "all" ? "this server offers no capture" : "Settings › Multi-perf";
      setStatus('<span class="badge warn">' + name + ': no steps</span> ' +
                (note ? esc(note) : chain === "all" ? where : "name them in " + where), "warn");
      S.DOC.statusKind = "warn";
      S.fireOutcome = name + " has no steps (" + (note || where) + ")";
      return S.fireOutcome;
    }
    const gen = S.DOC.selection;
    S.queuePress = LaunchRules.newCancelId();
    // the id every step carries (fireArmedInner): a build-first press's own, else the chain's
    const press = S.chainPress = shot && shot.pressId ? shot.pressId : S.queuePress;
    const q = S.queue = { state: "running", at: 0, steps: steps.slice(), why: null, chain };
    announceQueue(q);
    let stopped = null;
    let stepHold = firstHold;
    let line = null;               // the busy token of the chain's own line, while it is the step's
    const cancelledAt = (step, i) => "cancelled before " + step + " (" + (i + 1) + "/" + steps.length + ") was sent";
    try {
    for (let i = 0; i < steps.length; i++) {
      const step = steps[i];
      q.at = i; announceQueue(q);
      if (pressCancelled(press)) { stopped = cancelledAt(step, i); q.why = stopped; break; }
      // Multi-perf's NCU step decides on the probe's answer: it waits for one that has not come, and asks it again
      // after its own waits (fireArmedInner); a late "none here" skips NCU quietly and the rest run.
      const ncu = own && step === "profile";
      // The step's line carries the chain's [cancel] from the press until the step's engine draws its own, so the waits
      // before a step is sent (the probe's answer, the fire's own) can be cancelled too, and then nothing is sent.
      const word = LiveParts.STEP_WORDS[step] || step;
      line = window.OutputPane?.showBusy?.(esc(name) + " &middot; " + esc(word) + " (" + (i + 1) + "/" + steps.length +
        ")" + (ncu && !probeKnown() ? ", waiting for the GPU boundary's answer" : "") + "&hellip;",
        { op: word, cancelId: press, startedAt: progressStartedAt }) ?? null;
      if (ncu) {
        const g0 = S.armedFireGen;
        await probeAnswered(() => pressCancelled(press));
        if (pressCancelled(press)) { stopped = cancelledAt(step, i); q.why = stopped; break; }
        if (S.armedFireGen !== g0 || S.queue !== q || S.DOC.selection !== gen) {
          stopped = "a newer build took over"; q.why = stopped; break;
        }
        if (noNcu()) { q.skipped = noNcu(); continue; }
      }
      const mine = S.armedFireGen + 1;
      S.fireResult = undefined; S.fireOutcome = null;
      await fireArmedInner(step, shot, ncu ? NCU_OFF : true, stepHold, hold => { stepHold = hold; }, progressStartedAt);
      // A newer build's fire took over: its own queue runs; this one stops without a word.
      if (S.armedFireGen !== mine || S.DOC.selection !== gen) {
        stopped = "a newer build took over"; q.why = stopped; break;
      }
      const off = ncu ? ncuOff() : null;
      if (off) { q.skipped = off; continue; }
      const dispatched = S.fireOutcome === "dispatched";
      if (!dispatched && pressCancelled(press)) { stopped = cancelledAt(step, i); q.why = stopped; break; }
      const sum = stepSummary(step, S.fireResult, dispatched ? null : (S.fireOutcome || "skipped"));
      if (rec && !rec.ended) rec.steps.push(sum);
      // a step that compared nothing (ok null) is no failure, so the steps go on
      if (sum.ok === false) {
        stopped = "stopped at " + step + " (" + (i + 1) + "/" + steps.length + "): " + (sum.why || "failed");
        q.why = stopped;
        // A skip already said why on the strip; a failed reply speaks here.
        if (dispatched) {
          setStatus('<span class="badge warn">' + name + ' stopped</span> at <b>' + esc(step) + "</b> (" + (i + 1) +
                    "/" + steps.length + ") · " + esc(sum.why || "failed"), "warn");
          S.DOC.statusKind = "warn";
        }
        break;
      }
    }
    } finally { if (stepHold) stepHold(); }
    // A chain that ends on its own line (stopped, or its last step left quietly before its engine drew one) says so, in
    // the working view even when a look shows (clearBusy refuses a line that is no longer this one).
    if (line != null && window.OutputPane?.clearBusy)
      OutputPane.clearBusy('<span class="badge warn">' + esc(name) + (stopped ? " stopped" : " done") + "</span>" +
        (stopped ? ' <span class="se-reason">' + esc(stopped) + "</span>" : ""), line, { held: true });
    q.state = stopped ? "stopped" : "done";
    if (!stopped) q.at = steps.length;
    announceQueue(q);
    return stopped;
  }
  // The Overview's [everything] (`mode` "all"; its [multi-perf] button is gone): an edited source builds first and the build runs the
  // steps (a one-shot, as a press does). `steps`: an agent's own list (pairloop.js), run on the cubin on screen; its
  // request built first when it had to. `stepLaunch`: keys its steps send beside the panel's. `req`: that request's id,
  // which the loop record and each step's result carry and no op sends (pairloop.js step).
  function queueNow(steps, stepLaunch, mode, req) {
    // a visitor's preview runs nothing: the press asks them to sign in, as every verb's does (launchrun.js launch),
    // where it used to stop at runnable() and say nothing
    if (Panes.preview()) { KPreview.ask(); return Promise.resolve(null); }
    const chain = mode === "all" ? "all" : "perf", name = LiveParts.CHAINS[chain];
    // the chain runs the cubin on screen and builds only an edit, which a twin never holds
    if (!runnable()) return Promise.resolve(null);
    if (S.busy) {
      setStatus('<span class="badge warn">' + name + ' waits</span> a build is running; press ' + name + ' when it lands',
                "warn");
      S.DOC.statusKind = "warn";
      return Promise.resolve(null);
    }
    // No list rides the build: its fire reads the chain's steps then, with whatever the NCU probe says by then.
    if (Array.isArray(steps) && steps.length)
      return fireArmed("perf", { mode: "perf", steps: steps.slice(), docGen: S.DOC.selection,
                                 stepLaunch: stepLaunch && typeof stepLaunch === "object" ? stepLaunch : null,
                                 req: typeof req === "string" && req ? req : null });
    // A build whose inline SASS is not applied builds first too, as a press does (launchpane.js buildFirstWhy), and
    // never over a SASS edit of the person's, stacked or undone, which the build would drop.
    if (S.DOC.dirty || (window.AppLive?.inlineSassUnapplied?.() && !window.SassEdit?.sassEdits?.())) {
      let bag;
      try { bag = T.autoBag ? T.autoBag() : undefined; } catch (e) { bag = undefined; }
      return Promise.resolve(buildOwned({ then: chain, launch: bag, trigger: name }));
    }
    return fireArmed(chain, null);
  }

  // `auto`: whether the trigger is automatic, which decides whether the stored step still fires (liveedit.js
  // armedNow); left out, it is the build's own (S.DOC.operation).
  async function fireArmed(mode, shot, given, progressStartedAt = performance.now(), auto) {
    // The page's busy chip keeps a quiet bridge from the build to its run (or a queue's steps): no blink between.
    S.firing = (S.firing || 0) + 1; S.firingMode = mode;
    if (typeof KBusy !== "undefined") T.busySync();
    // A one-shot arm is consumed by its own fire decision, by identity, never carried into the next build.
    S.fireOutcome = null;
    S.fireResult = undefined;
    const rec = given || (S.lh ? S.lh.open(null) : null);
    if (rec && shot && shot.req) rec.req = shot.req;
    let stopped = null;
    // The run row stays busy from the build to its step: the step's waits (the preview, the SASS pane's run state)
    // take up to seconds, and the row lit up between them. fireArmedInner swaps this hold for its own in one task.
    const LP = window.LaunchPanel, actor = window.PairLoop && PairLoop.actorNow ? PairLoop.actorNow() : null;
    const bridge = LP && LP.holdBusy
      ? LP.holdBusy((actor === "agent" ? "agent · " : "auto ") + mode, { verb: mode === "power" ? "time" : mode,
          name: typeof S.DOC.name === "string" ? S.DOC.name : null, actor, press: shot?.pressId }) : null;
    const endSpan = window.BuildProfile?.begin?.("capture steps");
    try {
      if (LiveParts.isChain(mode)) {
        const listed = !!(shot && shot.steps);         // a trigger's own list, else the chain's
        stopped = await runQueue(listed ? shot.steps : queueSetting(mode), shot, rec, !listed, mode, bridge, progressStartedAt);
      }
      else {
        const mine = S.armedFireGen + 1;
        await fireArmedInner(mode, shot, undefined, bridge, undefined, progressStartedAt, auto);
        // A newer fire took over: the shared reply and outcome are its own, not this step's.
        if (S.armedFireGen !== mine) S.lh?.step(rec, mode, null, "a newer build took over");
        else S.lh?.step(rec, mode, S.fireResult, S.fireOutcome === "dispatched" ? null : S.fireOutcome);
      }
    }
    finally {
      if (bridge) bridge();         // a step that stopped before its own hold
      S.firing = Math.max(0, (S.firing || 0) - 1);
      if (typeof KBusy !== "undefined") T.busySync();
      S.lh?.end(rec, stopped || (!LiveParts.isChain(mode) && S.fireOutcome !== "dispatched" ? S.fireOutcome : null));
      endSpan?.();
      if (shot && S.DOC.shot === shot) S.DOC.shot = null;
      // launch() left "building first, then X…" on the verdict line for the fire to
      // replace: a fire that did not dispatch replaces it here. A newer press's spinner
      // or verdict is left alone; a fire with no chain took no spinner.
      const token = shot ? shot.busyToken : null;
      // Dispatched, yet the chain's spinner is still the line: the engine returned without a word.
      if (S.fireOutcome === "dispatched" && token != null && window.OutputPane &&
          OutputPane.busyToken && OutputPane.busyToken() === token) {
        const sel = document.getElementById("func");
        S.fireOutcome = shot.docGen !== S.DOC.selection ? "the document changed before its result"
          : S.busy ? "a newer build started before it was sent"
          : mode === "trace" ? "the trace ended without a result here; the Source pane says why"
          : !(sel && sel.value) ? "no kernel function is selected"
          : "the " + (mode === "ktime" ? "Warp timeline" : esc(mode)) + " engine was busy or not ready and sent nothing; press " + (mode === "ktime" ? "Warp timeline" : esc(mode)) + " again";
      }
      if (S.fireOutcome !== "dispatched")
        endChain(shot, mode, S.fireOutcome || "the armed fire was skipped (superseded, disarmed or the document changed)");
      window.KBusy?.flush?.();
    }
  }
  function endChain(shot, mode, why, owner) {
    const token = shot ? shot.busyToken : null;
    if (!owner?.patchSuperseded && !shot?.superseded && (!shot || shot.docGen === S.DOC.selection) && S.DOC.inlineError && window.OutputPane?.showError) {
      const label = LiveParts.modeLabel(mode);
      const outcome = S.DOC.inlineError.run?.invalidated ? " result discarded" : " skipped";
      const html = '<span class="badge bad">' + esc(label) + outcome + '</span> ' +
        '<span class="se-reason">' + why + '</span> ' +
        '<button type="button" data-ks-act="source-problems">Show errors</button> ' +
        '<button type="button" data-ks-act="source-rebuild">Build again</button>';
      // Automatic builds report through their own inline-SASS capture. A press may
      // replace only the progress/result line bearing its original busy token.
      if (token != null) OutputPane.clearBusy?.(html, token, {held: true, terminal: true});
      return;
    }
    if (token != null && window.OutputPane && OutputPane.clearBusy)
      OutputPane.clearBusy('<span class="badge warn">' + (LiveParts.CHAINS[mode] ? esc(LiveParts.CHAINS[mode]) +
                           " did not run" : "no " + (mode === "ktime" ? "Warp timeline" : esc(mode))) + "</span> " +
                           '<span class="se-reason">' + why + "</span>", token, {held: true});
  }
  // An arm handed off that never reaches fireArmed (the inline-SASS leg did not land).
  function dropArm(shot, mode, why, rec, owner) {
    if (shot && S.DOC.shot === shot) S.DOC.shot = null;
    if ((owner?.patchSuperseded || shot?.superseded) && rec?.build) rec.build.stale = true;
    else if ((!shot || shot.docGen === S.DOC.selection) && (!rec?.kernel || rec.kernel === S.DOC.name) &&
        rec?.build && S.DOC.inlineError)
      LiveParts.patchFailed(rec.build, S.DOC.inlineError);
    endChain(shot, mode, why, owner);
    S.lh?.end(rec, why);
  }
  // A press that brought its own compare ("Run alone", a Power capture: launchrun.js stepOf) hands it to its fire,
  // which then runs as the press said rather than as the chooser says.
  const ownsCompare = (shot) => !!(shot && shot.stepLaunch && "compare" in shot.stepLaunch);
  // An armed Run or Time's request, sent while its inline SASS patch still loads the patched rows (liveinline.js
  // afterInlineSass), so the GPU starts sooner. fireArmedInner still fires in its turn and builds the same body, and
  // SassEdit.runCompare then collects this reply rather than sending again. Only a request that fireArmedInner would
  // send at once goes ahead: anything it would wait for or refuse is left to it.
  function runAhead(mode, shot) {
    // each refusal names its gate (LiveEdit.aheadRefusals), so a test or a person reading why a run did not go
    // ahead sees the gate that was shut when it asked, not the state seconds later
    const no = (why) => {
      const log = S.aheadRefusals || (S.aheadRefusals = []);
      log.push([Math.round(performance.now()), why]);
      if (log.length > 40) log.shift();
      return false;
    };
    try {
      const LP = window.LaunchPanel, SE = window.SassEdit, RC = window.RefCompare;
      if ((mode !== "run" && mode !== "time") || armedNow() !== mode || S.armed === "last") return no("mode");
      if (!(SE && SE.runAhead && SE.canRun && SE.canRun())) return no("canRun:" + (SE?.whyNoRun?.() || "?"));
      if (!(LP && LP.blocked && LP.paramsOf)) return no("panel");
      // fireArmedInner first waits for the panel's preview, plan save or load, which the launch and plan follow
      if (!(LP.settled && LP.settled())) return no("settled");
      if (!Panes.execAvailable(S.API)) return no("execAvailable");
      if (S.busy) return no("busy");
      if (S.DOC.dirty) return no("dirty");
      if (S.DOC.inlineError) return no("inlineError");
      // Your Modal GPU's runs are relayed and stamped: they go in their turn, as inlineSassRunBag sends none ahead
      if (window.KboxLink?.view?.().on) return no("relayed");
      const psub = LP.subject ? LP.subject() : null;
      if (psub && psub.kind && psub.kind !== "artifact") return no("subject");
      if (RC && RC.known && !RC.known()) return no("refUnknown");
      if (S.pressCancelled?.(shot?.pressId || null)) return no("cancelled");
      if (LP.blocked("run")) return no("blocked");
      // a compare its fire would refuse is never sent ahead alone
      if (!ownsCompare(shot) && LP.compareRefusal && LP.compareRefusal({ timed: mode === "time" })) return no("compare");
      if (LP.isBusy && LP.isBusy(shot?.pressId)) return no("panelBusy");
      // the launch fireArmedInner builds for this mode and press
      const launch = LP.paramsOf("run", { timed: mode === "time" });
      if (shot && shot.pressId && launch) launch.cancel_id = shot.pressId;
      if (shot) LiveParts.stepInto(launch, shot.stepLaunch);
      return SE.runAhead({ launch }) || no("sassEdit");
    } catch (e) { return no("error: " + (e && e.message)); }
  }
  // `queued`: the queue armed this step (runQueue); a newer fire still supersedes it (armedFireGen). `bridge`:
  // fireArmed's hold on the run row, released where this step takes its own.
  async function fireArmedInner(mode, shot, queued, bridge, keepHold, progressStartedAt = performance.now(), auto) {
    // `time` is the run engine with a forced bench: engine questions ask `verb`, armed-mode ones `mode`.
    // `power` (everything's step) is the Overview's [power]: a timed run with power capture.
    const verb = mode === "time" || mode === "power" ? "run" : mode;
    // the press this fire belongs to (a build-first press, or a chain's steps): its cancel on the page ends every wait
    // below, and then nothing is sent
    const pressId = shot && shot.pressId ? shot.pressId : queued && S.queuePress ? S.queuePress : null;
    const cancelled = () => !!S.pressCancelled?.(pressId);
    const CANCELLED_WHY = "you cancelled it before it was sent";
    const mine = ++S.armedFireGen;
    const gen = S.DOC.selection;
    const armedIs = () => (queued ? mode : armedNow(auto));
    const skip = (why) => {
      S.fireOutcome = why;
      setStatus('<span class="badge warn">' +
                (shotLive(S.DOC.shot) && S.DOC.shot.mode === mode ? "" : "auto ") +
                esc(mode) + ' skipped</span> ' + why, "warn");
      S.DOC.statusKind = "warn";
    };
    // multi-perf's own NCU step (runQueue) where the probe now says this deployment profiles nothing: quiet, not a stop
    const ncuGone = () => mode === "profile" && queued === NCU_OFF && !!noNcu();
    const refuse = (blocked) => {
      if (ncuGone()) S.fireOutcome = NCU_OFF;
      else skip("needs " + esc(blocked));
    };
    if (!Panes.execAvailable(S.API)) {
      const LP = window.LaunchPanel;
      skip("needs " + esc((LP && LP.gpuRefusal && LP.gpuRefusal()) ||
                          (LP && LP.NOGPU_REFUSAL) || "a GPU, and none is connected to this server"));
      return;
    }
    // A pinned project row's bag is that row's; the armed engines run the document on screen.
    const psub0 = (window.LaunchPanel && LaunchPanel.subject)
      ? LaunchPanel.subject() : null;
    if (psub0 && psub0.kind && psub0.kind !== "artifact") {
      skip("the Execution pane is aimed at a " + esc(psub0.kind) +
           " subject — select a kernel of this document to aim it back");
      return;
    }
    // A renamed artifact invalidated the panel's preview; dispatching before its
    // answer would drop every index-keyed half of the bag. ready() waits for it.
    if (window.LaunchPanel && LaunchPanel.ready) {
      try { await LaunchPanel.ready(); } catch (e) { /* preview refused */ }
      if (mine !== S.armedFireGen || S.DOC.selection !== gen) return;
      if (cancelled()) { skip(CANCELLED_WHY); return; }
    }
    // Run and Perf wait for the pin read when comparing against "ref" or "stated", so they never drop a check
    // because the pin arrived late; Power (powerCapture: true) and "none"/"original"/"stateB" go at once, and so does
    // a press whose own compare is laid over the bag below (a Run alone's null), which names what it compares.
    const RC = window.RefCompare;
    let follows = true;
    try {
      const c = ownsCompare(shot) ? shot.stepLaunch.compare
        : LaunchPanel.paramsOf(verb, { timed: mode !== "run", powerCapture: mode === "power", ref: true, stated: true }).compare;
      follows = c === "ref" || c === "stated";
    } catch (e) { /* the bag is not readable yet: wait as for any pin */ }
    if (verb === "run" && follows && RC && RC.known && RC.whenKnown && !RC.known()) {
      // an edit while the reference builds supersedes the patch this run would execute: its own build fires anew
      const gone = () => mine !== S.armedFireGen || S.DOC.selection !== gen || armedIs() !== mode || S.DOC.dirty;
      await RC.whenKnown(60000, () => gone() || cancelled());
      if (cancelled()) { skip(CANCELLED_WHY); return; }
      if (gone()) return;
      if (!RC.known()) { skip("the reference pin was not read in time, so nothing was sent"); return; }
    }
    if (!(window.LaunchPanel && LaunchPanel.blocked) ||
        (AUTORUN_MODES.indexOf(armedIs()) < 0 && !(queued && mode === "power")) || armedIs() !== mode) {
      if (!(window.LaunchPanel && LaunchPanel.blocked))
        skip("the Execution pane is not loaded on this page");
      return;
    }
    let blocked = LaunchPanel.blocked(verb);
    if (blocked) {
      refuse(blocked);
      return;
    }
    if (verb !== "trace") {
      if (!(window.SassEdit && SassEdit.runCompare)) {
        skip("the " + esc(verb) + " engine is not loaded on this page");
        return;
      }
      // The run and profile engines return a silent null while the SASS pane refetches
      // its patch state, which it always does right after a recompile. Wait briefly,
      // and say so if it never lands.
      if (typeof SassEdit.canRun === "function") {
        const t0 = performance.now();
        while (!SassEdit.canRun() && performance.now() - t0 < 4000 && !cancelled()) {
          // one frame: the run starts as soon as the patch state lands, not up to 100 ms after
          await new Promise((r) => { setTimeout(r, 16); });
          if (mine !== S.armedFireGen) return;   // superseded by a newer fire
        }
        if (cancelled()) { skip(CANCELLED_WHY); return; }
        // Switched documents while waiting: firing would spend a run on the new kernel.
        // Silent, as every away-outcome here: the strip belongs to the new kernel.
        if (S.DOC.selection !== gen) return;
        if (armedIs() !== mode) return;       // disarmed while we waited
        if (!SassEdit.canRun()) {
          skip("the SASS pane has not loaded this artifact's run state " +
               "(or another run is still in flight)");
          return;
        }
        blocked = LaunchPanel.blocked(verb);
        if (blocked) {
          refuse(blocked);
          return;
        }
      }
    }
    let bag, replayed = false;
    try {
      // on a shared GPU rerun last is a plain run or time with the panel's bag, never a Power capture's replayed one
      const rec = (!shot && S.armed === "last" && !sharedNow()) ? lastRec() : null;
      replayed = !!(rec && rec.verb === mode && rec.params && sameSubject(rec));
      bag = replayed
        ? { launch: Object.assign({}, rec.params) }
        : { launch: LaunchPanel.paramsOf(verb,
            mode === "time" ? { timed: true } : mode === "power" ? { timed: true, powerCapture: true }
              : mode === "run" ? { timed: false } : null) };
      // A replayed profile asks for the raw report as the settings say now, not as when it was recorded (dlready.js).
      if (rec && mode === "profile" && bag.launch && window.DlReady) {
        if (DlReady.wantReport(KSettings.get("launch.profileReport"))) bag.launch.report = true;
        else delete bag.launch.report;
      }
      // A build-first press's fire carries its id, so a cancel by it refuses the fire too.
      if (shot && shot.pressId && bag.launch) bag.launch.cancel_id = shot.pressId;
      // A chain's steps share one id, so its line's [cancel] stops this step and the server refuses the ones after it.
      else if (queued && bag.launch && S.queuePress) bag.launch.cancel_id = S.queuePress;
      if (shot) LiveParts.stepInto(bag.launch, shot.stepLaunch);
      if (shot && shot.req) bag.req = shot.req;     // beside the launch, never in it: the engine's result names it
      bag.progressStartedAt = progressStartedAt;
      bag.progress = shot?.busyToken != null;
      bag.afterRun = shot?.afterRun;
    } catch (e) {
      skip(esc(e.message || String(e)));
      return;
    }
    // A Run or Perf whose chooser names a target it cannot use now is refused in the press's own words (#lxCmpWarn),
    // never run alone in silence. A replay or a press that brought its own compare runs as it was asked; Power runs
    // alone anyway.
    if (verb === "run" && mode !== "power" && !replayed && !ownsCompare(shot) && LaunchPanel.compareRefusal) {
      const timed = { timed: mode === "time" };
      const why = LaunchPanel.compareRefusal(timed);
      if (why) {
        skip(esc(why));
        // #lxCmpWarn's Run alone then repeats this verb, as for a press
        if (LaunchPanel.noteCompareRefused) LaunchPanel.noteCompareRefused(timed);
        return;
      }
    }
    // The armed fire holds the panel's BUSY token like a press, so a press meanwhile
    // is refused in words; the release is single-use and generation-checked. Taken,
    // never stolen: wait briefly for the panel to free, else skip in words.
    let release = null;
    if (bridge) bridge(true);       // transfer to the step below in this task, without waiting for the loop to end
    if (LaunchPanel.holdBusy) {
      if (typeof LaunchPanel.isBusy === "function") {
        const t0 = performance.now();
        while (LaunchPanel.isBusy(shot?.pressId) && performance.now() - t0 < 5000 && !cancelled()) {
          await new Promise((r) => { setTimeout(r, 16); });
          if (mine !== S.armedFireGen) return;   // superseded by a newer fire
          if (S.DOC.selection !== gen) return;
          if (armedIs() !== mode) return;     // disarmed while we waited
        }
      }
      // typeof: the pure tests run this function without NAME. An agent's request says so on the face
      // ("agent · ktime", docs/PAIR_LOOP.md "The protocol").
      const actor = window.PairLoop && PairLoop.actorNow ? PairLoop.actorNow() : null;
      release = LaunchPanel.holdBusy((actor === "agent" ? "agent · " : "auto ") + mode,
        { verb: mode === "power" ? "time" : mode, name: typeof S.DOC.name === "string" ? S.DOC.name : null, actor, press: shot?.pressId, startedAt: progressStartedAt });
      if (release === null) {
        skip("another operation from the Execution pane is still running " +
             "— it fires again on the next clean recompile");
        return;
      }
    }
    // Last-instant re-check: the waits span up to ~9 s, and a newer recompile would
    // make a plain dispatch land as upgrade_pending. canRun is briefly false after
    // every recompile and a trace does not use that engine, so it is not asked.
    if (S.busy || (verb !== "trace" && typeof SassEdit.canRun === "function" &&
                 !SassEdit.canRun())) {
      if (release) release();
      skip("a newer recompile started while this fire waited — its own " +
           "verified landing fires the armed run instead");
      return;
    }
    // A fire is for the text last built (a press on edited text builds first): an edit during the waits above leaves
    // that text behind, so the run would show a result for a source no longer on screen (and
    // an automatic build's fire has no shot, so this asks of every fire).
    if (S.DOC.dirty) {
      if (release) release();
      skip("the source changed after this build, so its run was not sent — build again to run it");
      return;
    }
    if (ncuGone()) {                          // the probe answered during the panel wait
      if (release) release();
      S.fireOutcome = NCU_OFF;
      return;
    }
    if (cancelled()) {
      if (release) release();
      skip(CANCELLED_WHY);
      return;
    }
    S.fireOutcome = "dispatched";
    try {
      // The engine's reply, for the queue and the loop record.
      if (verb === "trace") {
        S.traceReply = null;
        await runTrace(bag);
        S.fireResult = S.traceReply ? { payload: S.traceReply } : null;
      }
      else if (verb === "run") S.fireResult = await SassEdit.runCompare(bag);
      else if (verb === "ktime") S.fireResult = await SassEdit.runKtime(bag);
      else if (verb === "sass_trace") S.fireResult = await SassEdit.runSassTrace(bag);
      else if (verb === "profile") S.fireResult = await SassEdit.runProfile(bag);
      else skip("no automatic engine for " + esc(mode));
    } catch (e) {
      // The engines report their own failures; re-throwing would only add an unhandled rejection.
    } finally {
      if (release) { if (keepHold) keepHold(release); else release(); }
    }
  }
  // The /api/trace body of one capture of the open document: `L` is the panel's bag (LaunchRules.paramsFor
  // "trace"); without it this pane's controls rule, and an untouched panel sends the same body. /api/trace
  // honours an explicit grid/block but never inherits one. The CUDA trace tab's size chip posts the same body
  // with plan_only, so what it sizes is what a press captures.
  function traceBody(L) {
    L = L || {};
    const name = sanitizeName(S.DOC.name);
    const body = { name };
    // Only an explicit pick travels; blank lets the server setting rule.
    if (L.gpu) body.gpu_type = L.gpu;
    else {
      // "auto": a trace compiles the source again for its GPU's arch (serve/run/trace.py), so it is
      // a build and targets the GPU the picker names (Boundary.buildGpu), unless a layer
      // below (gpuHeld: the kernel's record, a project default) already answers, which a request
      // value would outrank.
      const rgt = (window.Boundary && !L.gpuHeld)
        ? Boundary.buildGpu(S.DOC.arch, S.DOC.name) : null;
      if (rgt) body.gpu_type = rgt;
    }
    // `smem` is inherited from the record, so omitting it lets the record win; grid and block are the trace's own.
    if (L.grid) body.grid = L.grid;
    if (L.block) body.block = L.block;
    if (L.smem !== undefined && String(L.smem).trim() !== "")
      body.smem = parseInt(L.smem, 10) || 0;
    // The fill and args resolve as a run's do, so the trace fills what was typed; both
    // stay conditional, so an untouched panel sends the same body.
    const tinp = (window.LaunchPanel && LaunchPanel.inputBody)
      ? LaunchPanel.inputBody(L) : null;
    if (tinp) body.input = tinp;
    if (L.args && Object.keys(L.args).length) body.args = L.args;
    // The trace inherits the remembered launch, so "ignore it" must reach this dispatch too.
    if (L.stored_launch === false) body.stored_launch = false;
    // A press traces the kernel on screen and nothing else. Without `kernel` the serve
    // compiles and launches every __global__ of the file in turn and stops at the first failure, so a fault
    // in another kernel lost this one's trace; agents can still ask for the whole file.
    const fn = ($("func") && $("func").value) || "";
    if (fn) body.kernel = fn;
    // `scope: "block"`: each __sass__ block's binder values against its `else` twin, and every CUDA
    // operation beside them unless the CUDA ops box is off (docs/INLINE_SASS.md §15).
    if (L.scope === "block") {
      body.scope = "block";
      if (Array.isArray(L.blocks) && L.blocks.length) body.blocks = L.blocks;
      if (Number.isInteger(L.iters) && L.iters > 1) body.iters = L.iters;
      if (L.ops === false) body.ops = false;
      if (L.reference === false) body.reference = false;
      if (Array.isArray(L.lines)) body.lines = L.lines;
    }
    // one warp, every warp, or a set of warps as text (launchrules.js parseWarp and parseWarpSet
    // read the box the same way); a press brings its own, and a trace with no press reads the box
    if (typeof L.warp === "number") body.warp = L.warp;
    else if (L.warps) body.warps = L.warps;
    else {
      const wEl = $("edWarp");
      const wraw = (wEl ? wEl.value : "").trim().toLowerCase();
      if (wraw === "all" || wraw === "*" || wraw === "-1") body.warp = -1;
      else if (/^\d+$/.test(wraw)) body.warp = +wraw;
      else if (wraw.includes("=")) body.warps = wraw;
    }
    return body;
  }
  async function runTrace(opts) {
    if (!runnable() || S.busy) return;
    // A trace runs the artifact's stored source (blocktrace_ops.user_source), so
    // unbuilt edits are invisible to it: build first, then trace.
    if (S.DOC.dirty && !(opts && opts.fromChain)) {
      // The build is this press's leg and carries its cancel id; it fires the trace once verified.
      const pressId = opts && opts.launch && opts.launch.cancel_id;
      buildOwned({ then: "trace",
                  launch: pressId ? { cancel_id: pressId } : undefined,
                  note: '<span class="badge warn">edited</span> the trace reads ' +
                        'the BUILT source — building first so it describes what ' +
                        'you wrote; ' });
      return;
    }
    S.traceInFlight = true;
    const endResultWork = S.beginResultWork?.();
    S.busy = true; paintButtons();
    try {
      S.busyAuto = false; S.busyAutoName = null;   // a trace is never a cancellable automatic build
      // A remote trace takes seconds: a result must not paint over a document switched to meanwhile.
      const traceGen = S.DOC.selection;
      const capture = window.OutputPane?.beginCapture("trace", { afterRun: opts?.afterRun });
      const L = (opts && opts.launch) || {};
      const body = traceBody(L);
      Panes.withCancelId(body, L);             // the press's cancel id
      // Progress belongs to the reserved output line; keep the source footer's completed build readable.
      const traceBusy = window.OutputPane?.showBusy((opts?.progress ? "tracing&hellip;" : "tracing on the GPU&hellip;") +
        cancelLink(S.DOC.name), {op: "CUDA trace", step: true, cancelId: L.cancel_id, startedAt: opts?.progressStartedAt});
      const endProgress = () => {
        if (traceBusy != null) window.OutputPane?.clearBusy('<span class="se-note">trace superseded</span>', traceBusy);
      };
      let resp, p = null;
      try {
        resp = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/trace", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body) });
        p = await resp.json();
        S.traceReply = p;                  // the queue's and the loop record's view of this trace
      } catch (e) {
        S.traceReply = { ok: false, stage: "connection", error: String(e.message || e) };
        S.busy = false; paintButtons();
        window.OutputPane?.showTraceResult({ok: false, stage: "connection", error: String(e.message || e)}, {capture});
        if (S.DOC.selection === traceGen) renderUnreachable();
        return;
      }
      const accepted = window.OutputPane?.showTraceResult(p || {ok: false, error: "malformed response"}, {capture});
      if (accepted === false) { endProgress(); S.busy = false; paintButtons(); return; }
      if (S.DOC.selection !== traceGen) {
        S.busy = false; paintButtons(); return;
      }
      // the pair state's latest (sassedit.js announceResult)
      try {
        document.dispatchEvent(new CustomEvent("kscope:result", { detail: Object.assign({ kind: "cuda_trace",
          payload: p || null, name, fn: ($("func") && $("func").value) || "" }, opts && opts.req ? { req: opts.req } : {}) }));
      } catch (e) { /* a listener threw: the trace stands */ }
      if (!p || !p.ok) {
        renderOpError("trace", resp ? resp.status : 0, p || {});
        S.busy = false; paintButtons(); return;
      }
      const OP = window.OutputPane;
      if (OP) setStatus(OP.traceSummaryLine(p) + foldHtml(OP.traceVerdictLine(p) +
        OP.traceDetailsHtml(p) + (p.kernels || []).map(k => OP.stdoutHtml(k.stdout, k.kernel)).join("")), "ok");
      S.DOC.statusKind = "ok";
      await OP?.traceReady(capture);
    } finally {
      endResultWork?.();
      S.traceInFlight = false; S.busy = false; paintButtons();
    }
  }
  // A failed collected proof voids every action that ran ahead of it (phased.resolve_actions): say so where the user looks.
  function voidedBanner(q) {
    const v = q && q.voided_actions;
    if (!Array.isArray(v) || !v.length) return;
    const ops = v.map(a => a && a.op).filter(Boolean).join(", ");
    setStatus('<span class="badge err">identity proof FAILED</span> ' +
              (v.length + " result" + (v.length > 1 ? "s" : "") +
               " from the pending window " + (ops ? "(" + ops + ") " : "") +
               "are VOID — they ran a build whose split view was not " +
               "proven; the gate is a turnstile until 3 proofs pass"));
  }
  // Manual verify: collect the parked proof on demand; null when nothing is pending.
  function renderVerified(p) {
    setStatus((p.verified === false
      ? '<span class="badge warn">proof FAILED</span> the split view was not proven identical — the artifact stays unverified'
      : '<span class="badge ok">verified</span> identity proof landed') + T.clusterDimsNote(p));
    voidedBanner(p);
  }
  async function verifyNow() {
    const held = S.DOC, pv = held.verify;
    if (!pv || held.look || S.busy) return null;
    const dispatch = BuildProfile.dispatch({verb: "verify", trigger: "manual proof"});
    const owner = {document: held, selection: held.selection, pending: true, proving: true,
      target: null, accepted: null, clock: dispatch.id};
    held.operation = owner;
    const endResultWork = S.beginResultWork?.();
    S.busy = true; paintButtons();
    S.busyAuto = false; S.busyAutoName = null;   // the person's own proof is never a cancellable automatic build
    startTick("verifying (split + identity proof)", "", pv.name);
    const outcome = (kind, p) => ({kind, p, paths: pv.paths, texts: pv.texts, xtexts: pv.xtexts});
    let q = null;
    try {
      // a slice build's proof answers with the function's slice, as its automatic upgrade does
      const keep = pv.slice ? {inline_slice: pv.slice} : {};
      const resp = await BuildProfile.fetch(pv.project ? "api/project_build_upgrade" : "api/recompile_upgrade", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify(pv.project
          ? {id: pv.project, target: pv.target, upgrade_token: pv.token, inline_artifact: true, ...keep}
          : {name: pv.name, upgrade_token: pv.token, inline_artifact: true, ...keep})});
      q = await resp.json();
      // a reply that asks for a retry (a busy side build) left the proof parked: the link stays
      const again = q?.retry === true;
      if (q !== null && held.verify === pv && !again) held.verify = null;
      stopTick();
      if (q?.ok) {
        // the proof is the build's verdict over its early capture, whenever that lands (livebuild.js settleEarly)
        if (pv.build && T.settleEarly) T.settleEarly(pv.build, q, q.name || pv.name);
        if (documentCurrent(owner) && window.AppLive) {
          const file = q.artifact || pv.name + ".json";
          if (q.index || q.already_landed) await AppLive.refreshIndex(q.index, undefined, undefined, file);
          if (documentCurrent(owner)) {
            try {
              if (pv.slice && (q.artifact_slice || q.artifact_slice_error) && AppLive.adoptSlice)
                await AppLive.adoptSlice(file, inlineArtifactOk(q.artifact_slice) ? q.artifact_slice : null,
                                         artifactLoadOptions(owner, file), false, q.artifact_slice_error);
              else await AppLive.reloadKernel(file,
                inlineArtifactOk(q.artifact_json) ? q.artifact_json : undefined, artifactLoadOptions(owner, file));
            } catch (e) { /* the proof stands; panes retain the parts view */ }
          }
          // the proof committed a new build, whose source's reference is not built yet: its reply's pin is taken as a
          // build's is (livebuild.js adoptRefPin), so an ask for the older build's reference is asked again, and the
          // page builds the new one while it wants it (refcompare.js keepStated)
          if (documentCurrent(owner) && window.RefCompare && RefCompare.adopt) {
            if (q && q.name) RefCompare.forgetFail(q.name);
            RefCompare.adopt(q && q.ref_pin && typeof q.ref_pin === "object" ? q.ref_pin : null, owner.refStamp);
          }
        }
        finishOp(owner, outcome("verified", q));
      } else if (again) finishOp(owner, outcome("manual", q));
      else if (q) finishOp(owner, outcome("verify_failed", q));
      return q;
    } catch (e) {
      finishOp(owner, outcome("unreachable", q));
      return q;
    } finally {
      endResultWork?.();
      owner.pending = false; owner.target = null; owner.accepted = null;
      stopTick(); S.busy = false; paintButtons();
      document.dispatchEvent(new CustomEvent("kscope:source-mapping-ready"));
      // the build's held picks open now (app_load.js endSliceBuild), whatever the proof said
      if (pv.sliceToken && window.AppLive && AppLive.endSliceBuild) AppLive.endSliceBuild(pv.sliceToken);
      dispatch.painted();
      BuildProfile.finish(undefined, owner.clock);
    }
  }
  // "Build anyway (unsafe)": re-run the same patch once with `force`, only for the refusal on screen.
  function forceInlineSass(name, base) {
    const s = S.lastPatchSubject;
    if (!s || !s.p) return Promise.resolve({ ok: false, reason: "nothing to force: build first" });
    if (name && sanitizeName(name) !== s.name)
      return Promise.resolve({ ok: false, reason: "that refusal belongs to another kernel" });
    if (S.DOC.selection !== s.gen || S.DOC.file !== s.file)
      return Promise.resolve({ ok: false, reason: "the document changed since that build; build again" });
    if (S.DOC.dirty)
      return Promise.resolve({ ok: false, reason: "the source changed since that build; build again" });
    if (S.busy || S.inlineSassInFlight > 0)
      return Promise.resolve({ ok: false, reason: "a build or patch is running; wait for it" });
    S.inlineSassForce = { name: s.name, run: s.run, armed: s.armed || null,
                        base: /^[0-9a-f]{64}$/.test(String(base || "")) ? String(base) : null };
    return inlineSassPatch(s.p, s.gen).then((v) => ({ ok: v !== false }),
      (e) => ({ ok: false, reason: String((e && e.message) || e) }));
  }
  // Work from here: the working document's texts even during a look. Single-file targets only.
  function workingDoc() {
    return SrcView.isReady() && S.workingDocument.file ? S.workingDocument : null;
  }
  function workingTexts({ project = false } = {}) {
    const w = workingDoc();
    if (!w) return null;
    const files = {};
    let d = false;
    const base = project ? Object.assign({}, w.extras, w.base) : w.base;
    Object.keys(base).forEach((p) => {
      const t = SrcView.textOf(w.file + "::" + p);
      if (t == null && !project) return;
      files[p] = t ?? base[p];
      if (files[p] !== base[p]) d = true;
    });
    return { file: w.file, files, dirty: d };
  }
  // Working models go back to their base so the reload shows the new working copy.
  // Only models still holding exactly the saved text: later typing stays.
  function dropWorkingEdits(file, saved) {
    const w = workingDoc();
    if (!w || (file && w.file !== file)) return;
    Object.keys(w.base).forEach((p) => {
      const k = w.file + "::" + p;
      const t = SrcView.textOf(k);
      if (t == null || t === w.base[p]) return;
      // No `saved`: the caller vouches for the text on screen (the gate line's Restore, whose error names this text).
      SrcView.syncClean(k, w.base[p], saved ? { text: saved[p] } : { now: true });
    });
    computeDirty();
  }
  // A draft comes back as an unbuilt edit; never built automatically. Its caller is a press on Put back, or an automatic
  // one that saw an untouched editor in this same turn.
  function putBack(files) {
    if (S.DOC.look || !S.DOC.file || !SrcView.isReady() || !files) return false;
    let n = 0;
    Object.keys(files).forEach((p) => {
      if (S.DOC.paths.indexOf(p) < 0 || typeof files[p] !== "string") return;
      const k = S.DOC.key(p);
      if (SrcView.textOf(k) == null) SrcView.ensure(k, S.DOC.base[p] || "");
      if (SrcView.writeIf(k, { now: true }, files[p]).ok) n++;
    });
    computeDirty();
    cancelAuto();
    return n > 0;
  }
  return { fireArmed, endChain, dropArm, fireArmedInner, runAhead, runTrace, traceBody, voidedBanner,
    renderVerified, verifyNow, forceInlineSass, workingTexts, dropWorkingEdits, putBack,
    queueNow, queueSetting, queueNote };
};
