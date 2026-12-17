"use strict";
// Press transport (postPress/collectPress/resumePresses), request builders, run-ahead, and sanitizer rerun.

(function () {
  const esc = Panes.esc;
  let _h = {};
  let LIVE = false, NAME = null, P = null;
  let busy = false, busyName = null;
  let RESUMED_FOR = null, LAST_RUN = null;

  function sync(s) {
    ({ LIVE, NAME, P, busy, busyName } = s);
  }
  function bind(h) { _h = h; sync(h.state()); }

  const OP = () => (window.OutputPane || null);
  const FUNC = () => { const f = document.getElementById("func"); return f ? f.value : null; };
  const canEdit = () => !!(Panes.allowRun() && LIVE && P && P.cubin);
  const paintChip = () => { _h.setBusy(busy, busyName); _h.paintChip(); };
  const announceResult = (...a) => _h.announceResult(...a);

  const runGpuType = () => {
    const arch = (window.AppLive && AppLive.arch) ? AppLive.arch() : null;
    const name = window.LiveEdit && LiveEdit.artifactName ? LiveEdit.artifactName() : null;
    return (arch && window.Boundary && Boundary.resolveRunGpu)
      ? Boundary.resolveRunGpu(arch, name) : null;
  };

  function markerTwinBase() {
    try {
      const a = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
      const b = a && a.data && a.data.inline_sass;
      return !!(b && Number(b.blocks) > 0);
    } catch (e) { return false; }
  }

  function expectOnScreen(body) {
    if (!body || body.phase_a || body.version_id || body.capture_mode === "probe") return body;
    let pid = body.patch_id || 0;
    if (!pid && markerTwinBase()) {
      pid = window.AppLive && AppLive.activePatch ? AppLive.activePatch() : 0;
      if (!pid) return body;
    }
    const v = window.AppLive && AppLive.shownVersion ? AppLive.shownVersion(body.name, pid) : null;
    if (v) body.expect_version = v;
    return body;
  }

  function compareMode(L) {
    if (!L || typeof L !== "object" || !("compare" in L)) return undefined;
    const c = L.compare;
    if (c === true || c === "original") return "original";
    if (c === "ref" || c === "stated") return c;
    if (typeof c === "string" && (c.indexOf("v_") === 0 || c.indexOf("patch:") === 0)) return c;
    return null;
  }

  function applyCompareMode(body, L) {
    let cmp = compareMode(L);
    if (cmp === undefined) cmp = body.compare ? "original" : null;
    if (cmp === "original" && markerTwinBase()) cmp = null;
    if (cmp === null) { delete body.compare; delete body.ref; return null; }
    body.compare = true;
    if (cmp === "original") delete body.ref;
    else body.ref = cmp;
    return cmp;
  }

  function pressPatch(body, top) {
    if (Number.isInteger(top) && top > 0) body.patch_id = top;
    else if (!markerTwinBase()) body.patch_id = 0;
  }

  /**
   * Builds the `/api/sassrun` request body from launch options and patch context.
   * @param {?object} opts Dispatch options carrying `launch`, `phase_a`, and `sanitize`.
   * @param {?object} ctx Explicit `{ name, fn, top }` overrides.
   * @returns {object}
   */
  function runRequestBody(opts, ctx) {
    ctx = ctx || {};
    const name = ctx.name != null ? ctx.name : NAME;
    const fn = ctx.fn != null ? ctx.fn : FUNC();
    const top = ctx.top !== undefined ? ctx.top
      : ((P.stack || []).length ? P.stack[P.stack.length - 1] : null);
    const L = (opts && opts.launch) || {};
    const body = { name, function: fn };
    if (opts && opts.phase_a) body.phase_a = true;
    else if (top) { body.patch_id = top.id; body.compare = true; }
    else pressPatch(body, 0);
    if (!(opts && opts.phase_a)) applyCompareMode(body, L);
    // a run with no compare is held to the last comparable run's outputs: same or changed, never right (serve/
    // run_digests.py auto_baseline); a plan's [expected] still judges it where it has one
    if (!body.compare && !(opts && opts.sanitize)) body.same_as = "auto";
    if (L.expected === false) body.expected = false;
    if (L.input_checks && (body.compare || L.input_checks.only)) body.input_checks = L.input_checks;
    if (L.grid) body.grid = L.grid;
    if (L.block) body.block = L.block;
    if (L.smem !== undefined && String(L.smem).trim() !== "")
      body.shmem = parseInt(L.smem, 10) || 0;
    if (L.readback) body.readback = L.readback;
    if (L.readback_elements) body.readback_elements = L.readback_elements;
    if (L.readback_storage) body.readback_storage = L.readback_storage;
    if (L.capture) body.capture = L.capture;
    if (L.gpu) body.gpu_type = L.gpu;
    else if (!L.gpuHeld) {
      const rgt = runGpuType();
      if (rgt) body.gpu_type = rgt;
    }
    const inp = (window.LaunchPanel && LaunchPanel.inputBody)
      ? LaunchPanel.inputBody(L) : (L.input ? { pattern: L.input } : null);
    if (inp) body.input = inp;
    if (L.args && Object.keys(L.args).length) body.args = L.args;
    if (L.bench || L.bench === false) body.bench = L.bench;
    if (L.phased_timing !== undefined) body.phased_timing = L.phased_timing;
    if (L.stored_launch === false) body.stored_launch = false;
    if (L.remember !== undefined) body.remember = !!L.remember;
    if (opts && opts.sanitize) body.sanitize = opts.sanitize;
    return expectOnScreen(body);
  }

  /**
   * Sends a GPU press request, handling `wait_s` pending polling and 429 rate retries.
   * A Run, ktime or Profile press asks the serve to wait 2 s for its reply (wait_s, serve/run_pending.py WAIT_OPS).
   * A press that ends inside the wait gets its reply as before. A longer one answers pending with a run id, and
   * collectPress reads the reply by that id, so the press outlives a restart of the serve.
   * @param {string} url Endpoint path.
   * @param {object} body Request JSON body.
   * @param {?function(string): void} onWait Callback invoked with server wait status words.
   * @param {?object} resume Previously pending run metadata to resume instead of posting.
   * @returns {Promise<Response>}
   */
  async function postPress(url, body, onWait, resume) {
    const send = (u, b) => (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)(u, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(b) });
    if (resume) return collectPress(send, resume, onWait);
    const waits = /(^|\/)api\/(sassrun|ktime|profile)$/.test(url);
    const cid = body.cancel_id || "ui-" + Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 10);
    const press = async (b) => {
      const resp = await send(url, waits ? { ...b, cancel_id: cid, wait_s: 2 } : b);
      const pending = await pendingReply(resp);
      if (!pending) return resp;
      const reply = await collectPress(send, pending, onWait);
      if (typeof BuildProfile !== "undefined" && BuildProfile.replyOf) BuildProfile.replyOf(resp, reply);
      return reply;
    };
    const watch = body.cancel_id && typeof PanesBase !== "undefined" && PanesBase &&
      typeof PanesBase.pressWatch === "function" ? PanesBase.pressWatch(cid) : null;
    let resp, again = false;
    try {
      resp = await press(body);
      const fast = watch && resp.status === 429 && resp.clone && !resp.runId
        ? PanesBase.tooFast(429, await resp.clone().json().catch(() => null), resp) : null;
      again = !!fast && fast.wait >= 0 && await watch.pause(fast.wait);
    } finally {
      if (watch) watch.end();
    }
    if (again) { resp = await press(body); resp.rateResent = true; }
    if (body.patch_id !== 0 || resp.status !== 409 || !resp.clone) return resp;
    const r = await resp.clone().json().catch(() => null);
    if (!r || r.code !== "marker_twin_not_runnable" || r.patch_id !== 0) return resp;
    const { patch_id: _zero, ...none } = body;
    return press(none);
  }

  async function pendingReply(resp) {
    const size = resp && resp.headers && resp.headers.get ? Number(resp.headers.get("X-JSON-Bytes")) : 0;
    if (!resp || resp.status !== 200 || !resp.clone || size > 65536) return null;
    const r = await resp.clone().json().catch(() => null);
    return r && r.ok === true && r.pending === true && typeof r.id === "string" && r.id ? r : null;
  }

  /**
   * Polls `/api/run_result` until a pending GPU run finishes or exceeds the 5-minute outage cap.
   * @param {function(string, object): Promise<Response>} send Transport helper.
   * @param {object} pending Pending run descriptor carrying `id` and optional `note`.
   * @param {?function(string): void} onWait Wait-line updater.
   * @returns {Promise<Response>}
   */
  async function collectPress(send, pending, onWait) {
    const id = pending.id, DOWN_MS = 5 * 60000;
    const release = window.KSession && KSession.hold ? KSession.hold("api/run_result " + id) : () => {};
    let said = "", downSince = null;
    const say = (words) => { if (words !== said && onWait) onWait(said = words); };
    try {
      say(pending.note || "");
      for (let quick = 0; ; ) {
        await new Promise((ok) => setTimeout(ok, Math.min(2000, 250 * quick)));
        const sent = performance.now();
        let resp = null;
        try { resp = await send("api/run_result", { id, wait_s: 2 }); } catch (e) { resp = null; }
        quick = performance.now() - sent < 1000 ? quick + 1 : 0;
        const plain = resp && [502, 504].includes(resp.status) &&
          (resp.clone ? await resp.clone().json().catch(() => null) : null) === null;
        if (resp && resp.status !== 503 && !plain) {
          downSince = null;
          const r = await pendingReply(resp);
          if (!r) { resp.runId = id; return resp; }
          say(r.note || "");
          continue;
        }
        if (downSince === null) downSince = performance.now();
        if (performance.now() - downSince > DOWN_MS) {
          const gone = new Response(JSON.stringify({ ok: false, stage: "connection", code: "serve_unreachable", id,
            error: "The serve has not answered for 5 minutes, so the page stopped waiting for run " + id +
                   ". The run may still finish on the server." }),
            { status: 503, headers: { "Content-Type": "application/json" } });
          gone.runId = id;
          return gone;
        }
        say("the serve is restarting, and run " + id + " is still running");
      }
    } finally {
      release();
    }
  }

  const RESUME_VERBS = { sassrun: "run", ktime: "ktime", profile: "profile" };
  let RESUMING = false, RESUME_TIMER = null;
  async function resumePresses(tries = 0) {
    const LP = window.LaunchPanel, key = () => NAME + "\u00b7" + FUNC();
    if (RESUMING || !NAME || !LP || !LP.launch || !canEdit() || (!tries && key() === RESUMED_FOR)) return;
    const later = (ms, n) => { clearTimeout(RESUME_TIMER); RESUME_TIMER = setTimeout(() => resumePresses(n), ms); };
    const held = () => busy || !!(LP.isBusy && LP.isBusy());
    if (held()) { later(1000, tries); return; }
    RESUMING = true;
    let next = null;
    try {
      for (;;) {
        const name = NAME, fn = FUNC(), asked = key(), first = asked !== RESUMED_FOR;
        const t = await Panes.httpPost("api/run_status", { name });
        if (!(t && t.json && t.json.ok === true && Array.isArray(t.json.runs))) {
          if (tries < 36) next = [5000, tries + 1];
          return;
        }
        if (asked !== key()) return;
        const r = t.json.runs.find((x) => x && RESUME_VERBS[x.op] && x.cancel_id && x.function === fn);
        if (r && held()) { next = [1000, tries]; return; }
        RESUMED_FOR = asked;
        if (!r) {
          if ((first || tries) && tries < 2 && !t.json.runs.length) next = [5000, tries + 1];
          return;
        }
        const out = await LP.launch(RESUME_VERBS[r.op], {
          params: r.op === "sassrun" ? Object.assign({ compare: r.ref || !!r.compare }, r.expected === false ? { expected: false } : {}) : {},
          timed: r.op === "sassrun" && !!r.bench, tClick: performance.now() - 1000 * (Number(r.elapsed_s) || 0),
          resume: { id: r.id, note: r.note || "", cancel_id: r.cancel_id, patch_id: r.patch_id } });
        if (!out) return;
      }
    } finally {
      RESUMING = false;
      if (next) later(...next);
      else if (key() !== RESUMED_FOR) resumePresses();
    }
  }

  function waitLine(spin, what) {
    return (words) => {
      if (spin == null || !OP()?.advanceBusy) return;
      const own = document.createElement("span");
      own.innerHTML = what;
      OP().advanceBusy(words || own.textContent, spin);
    };
  }

  function compareSides(L, top) {
    if (!top) return { mode: null, twin: false };
    const mode = applyCompareMode({ patch_id: top.id, compare: true }, L);
    const asked = compareMode(L);
    return { mode, twin: mode === null && (asked === undefined || asked === "original") };
  }

  function twinRunWords() {
    const patching = !!(window.AppLive && typeof AppLive.isInlineSassPatching === "function" &&
                        AppLive.isInlineSassPatching());
    return patching ? "waiting for the inline-SASS patch, then running it" : "running the inline-SASS patch";
  }
  const twinRanWords = (pid) => "inline-SASS patch (p" + esc(pid) + "; p0 is the marker twin)";
  const TWIN_ALONE = "no comparison: the original is the marker twin";
  const TWIN_ALONE_TIP = "The original cubin of an inline-SASS build is the pre-pass marker twin, " +
    "whose marker loops fault the GPU, so the patch ran alone. Compare vs ref for a side to compare against.";

  const AHEAD_MS = 15000;
  let AHEAD = null, AHEAD_SEQ = 0;
  function runAhead(opts) {
    AHEAD = null;
    const stack = (P && P.stack) || [];
    const top = stack.length ? stack[stack.length - 1] : null;
    if (!canEdit() || busy || !top) return false;
    const L = (opts && opts.launch) || {};
    const body = runRequestBody(opts, { name: NAME, fn: FUNC(), top });
    Panes.withCancelId(body, L);
    const key = JSON.stringify(body);
    const reqId = "ui_ahead_" + Date.now().toString(36) + "_" + (++AHEAD_SEQ);
    const wait = { say: null };
    const reply = postPress("api/sassrun", { ...body, req_id: reqId }, (words) => wait.say && wait.say(words))
      .then(async (resp) => ({ status: resp.status, runId: resp.runId, json: await resp.json() }));
    reply.catch(() => { });
    AHEAD = { key, reqId, name: NAME, at: performance.now(), reply, wait };
    return true;
  }
  const dropAhead = () => { AHEAD = null; };
  // the body names the reference only as "ref", so a request sent ahead ran against the reference pinned then
  // (refcompare.js announces on window; a node harness's window may not listen)
  if (typeof window.addEventListener === "function") window.addEventListener("kernelscope:ref-changed", (e) => {
    const of = String((e && e.detail && e.detail.name) || "").replace(/\.json$/, "");
    if (AHEAD && (!of || of === AHEAD.name)) AHEAD = null;
  });
  // The body leaves out what the serve reads besides it (the plan, the acceptance tolerance, the boundary), and a
  // person changes those on the page, so any input while a request is ahead drops it, and the run then sends its own.
  // (A node harness may have no document.)
  if (typeof document !== "undefined" && typeof document.addEventListener === "function")
    ["pointerdown", "keydown", "input", "change"].forEach((type) => document.addEventListener(type, dropAhead, true));

  function takeAhead(body) {
    const a = AHEAD;
    AHEAD = null;
    const relayed = !!(window.KboxLink && KboxLink.view && KboxLink.view().on);
    if (!a || relayed || performance.now() - a.at >= AHEAD_MS) return null;
    if (a.key === JSON.stringify(body)) return a;
    const { expect_version: expect, ...rest } = body;
    return expect && a.key === JSON.stringify(rest) ? { ...a, expect } : null;
  }

  // Is a run's reply the reply of a run that expects saved state `vid`, though its request went before that state was
  // known? A reply that names what it measured must name that state, or its cubin (a compare's patched side).
  // One that names nothing it measured (a cancel, a refusal, a failed run) stands: sending again would run a failing
  // kernel twice, and only another client's build of this kernel in that instant could have run other bytes. A success
  // that names nothing is sent again.
  function measuredAs(r, vid) {
    if (!r || typeof r !== "object") return false;
    const cub = (r.patched && r.patched.cubin_sha256) || r.cubin_sha256;
    if (!r.measured_version_id && !cub) return r.ok !== true;
    const d = window.AppLive && AppLive.versionById ? AppLive.versionById(vid) : null;
    const want = d && d.hashes && d.hashes.cubin_sha256;
    return r.measured_version_id === vid || (!!want && cub === want);
  }

  function pendingRunParams(L) {
    L = L || {};
    const body = {};
    // the keys a riding run takes (serve/textedit.py _RUN_VOCAB); `expected: false` is the expected box unticked
    if (L.expected === false) body.expected = false;
    if (L.input_checks) body.input_checks = L.input_checks;
    if (L.grid) body.grid = L.grid;
    if (L.block) body.block = L.block;
    if (L.smem !== undefined && String(L.smem).trim() !== "")
      body.shmem = parseInt(L.smem, 10) || 0;
    if (L.readback) body.readback = L.readback;
    if (L.readback_elements) body.readback_elements = L.readback_elements;
    if (L.readback_storage) body.readback_storage = L.readback_storage;
    if (L.capture) body.capture = L.capture;
    if (L.gpu) body.gpu_type = L.gpu;
    else if (!L.gpuHeld) {
      const rgt = runGpuType();
      if (rgt) body.gpu_type = rgt;
    }
    const inp = (window.LaunchPanel && LaunchPanel.inputBody)
      ? LaunchPanel.inputBody(L) : (L.input ? { pattern: L.input } : null);
    if (inp) body.input = inp;
    if (L.args && Object.keys(L.args).length) body.args = L.args;
    if (L.bench || L.bench === false) body.bench = L.bench;
    if (L.phased_timing !== undefined) body.phased_timing = L.phased_timing;
    if (L.stored_launch === false) body.stored_launch = false;
    if (L.remember !== undefined) body.remember = !!L.remember;
    body.compare = true;
    applyCompareMode(body, L);
    if (!body.compare) body.same_as = "auto";
    return body;
  }

  function renderPendingRun(r, opts) {
    const o = opts || {};
    LAST_RUN = null;
    if (!OP()) return;
    const timed = o.verb === "time" || o.verb === "run" ? o.verb === "time"
      : !!(r && (r.benchmark || (r.patched && r.patched.benchmark)));
    if (r && !r.invalidated) announceResult(timed ? "time" : "run", r, o.fn || FUNC());
    OP().showRun(r, { fn: o.fn || FUNC(), pending: true, capture: o.capture,
                      panesPending: o.panesPending, resultClock: o.resultClock,
                      verb: o.verb,
                      topId: o.topId != null ? o.topId : ((r && r.patch_id) || 0),
                      invalidated: !!(o.invalidated || (r && r.invalidated)),
                      reason: o.reason });
  }

  function recordRunBody(body, fn) {
    if (!body || !body.name) { LAST_RUN = null; return; }
    LAST_RUN = { body: JSON.parse(JSON.stringify(body)),
                 name: body.name, fn: fn || body.function || "",
                 patch: body.patch_id === undefined ? null : body.patch_id || 0 };
    delete LAST_RUN.body.cancel_id;
  }

  /**
   * Re-runs the last `/api/sassrun` request under `compute-sanitizer` on a single cubin.
   * @param {string|boolean} tool Sanitizer tool name or boolean toggle.
   * @param {?object} want Subject identity matching the failing run on screen.
   * @returns {Promise<object>}
   */
  async function rerunSanitized(tool, want) {
    if (!LAST_RUN)
      return { ok: false, error: "there is no launch this pane can repeat " +
        "— a run that rode an Apply executed bytes with no patch id, and a " +
        "failing run is never remembered server-side. Run it from the " +
        "Execution pane, then debug the fault." };
    if (busy) return { ok: false, error: "a run is already in flight" };
    const wantPatch = want && want.patch_id != null ? (want.patch_id || 0) : null;
    if (want && ((want.name && want.name !== LAST_RUN.name) ||
                 (want.function && want.function !== LAST_RUN.fn) ||
                 (wantPatch != null && LAST_RUN.patch != null && wantPatch !== LAST_RUN.patch))) {
      return { ok: false, error: "the failing run on screen (" +
        (want.name || "?") + " / " + (want.function || "?") +
        (wantPatch != null ? " / p" + wantPatch : "") + ") is not " +
        "the last launch this pane posted (" + LAST_RUN.name + " / " +
        LAST_RUN.fn + (LAST_RUN.patch != null ? " / p" + LAST_RUN.patch : "") + ") — re-run it, then " +
        "debug the fault" };
    }
    const body = Object.assign({}, LAST_RUN.body, { sanitize: tool || true });
    const compared = !!body.compare;
    // a sanitizer run is no run of outputs to hold to the last one (runRequestBody leaves it off too)
    delete body.compare; delete body.ref; delete body.same_as;
    if (!(body.input_checks && body.input_checks.only)) delete body.input_checks;
    if (body.patch_id === undefined && wantPatch) body.patch_id = wantPatch;
    const fn = LAST_RUN.fn, name = LAST_RUN.name;
    busy = true; busyName = name; paintChip();
    if (OP()) OP().showBusy("re-running under compute-sanitizer " +
      "(instrumented kernels are 10-100x slower)&hellip;", { op: "sanitizer" });
    let r;
    try {
      const resp = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/sassrun", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body) });
      r = await resp.json();
    } catch (e) {
      r = { ok: false, error: "server unreachable" };
    }
    busy = false; paintChip();
    if (name !== NAME || fn !== FUNC())
      return { ok: false, stale: true,
               error: "the kernel changed while compute-sanitizer ran — result dropped" };
    const ran = !!r && (r.ok === true || (!!r.sanitizer && r.sanitizer.status !== "not_run"));
    if (OP()) OP().showRun(r || { ok: false, error: "malformed response" }, { fn, alone: compared && ran ? {
      warn: true, text: "compare off: the kernel ran alone under compute-sanitizer",
      tip: "compute-sanitizer runs one side only, so the side it compares against did not run and nothing was checked against it." } : null });
    return r;
  }

  window.SassEditPress = {
    bind, sync, runGpuType, markerTwinBase, expectOnScreen, compareMode,
    applyCompareMode, pressPatch, runRequestBody, postPress, pendingReply,
    collectPress, resumePresses, waitLine, compareSides, twinRunWords,
    twinRanWords, TWIN_ALONE, TWIN_ALONE_TIP, runAhead, dropAhead, takeAhead,
    measuredAs, pendingRunParams, renderPendingRun, recordRunBody, rerunSanitized,
  };
})();
