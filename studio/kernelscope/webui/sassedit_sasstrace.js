"use strict";
// SASS value trace capture, paged record loading, stored run listing, and replay.

(function () {
  const esc = Panes.esc;
  let _h = {};
  let NAME = null, LIVE = false, P = null, PGEN = 0;
  let busy = false, busyName = null;

  function sync(s) {
    ({ NAME, LIVE, P, PGEN, busy, busyName } = s);
  }
  function bind(h) { _h = h; sync(h.state()); }

  const OP = () => (window.OutputPane || null);
  const FUNC = () => { const f = document.getElementById("func"); return f ? f.value : null; };
  const canEdit = () => !!(Panes.allowRun() && LIVE && P && P.cubin);
  const kbrBanner = (html) => _h.kbrBanner(html);
  const paintChip = () => { _h.setBusy(busy, busyName); _h.paintChip(); };
  const announceResult = (...a) => _h.announceResult(...a);
  const pressPatch = (...a) => window.SassEditPress.pressPatch(...a);
  const postPress = (...a) => window.SassEditPress.postPress(...a);
  const expectOnScreen = (...a) => window.SassEditPress.expectOnScreen(...a);
  const runGpuType = () => window.SassEditPress.runGpuType();

  // ==== SASSTRACE-BEGIN ======================================================
  const TRACE_PAGE_KEYS = ["gpuHeld", "gpu", "smem"];
  /**
   * Builds the `/api/sass_trace` wire payload from launch panel parameters.
   * @param {string} name Artifact name.
   * @param {string} fn Kernel symbol name.
   * @param {number} top Active patch id or 0.
   * @param {?object} launch Launch panel parameter bag.
   * @param {?string} gpu Default resolved GPU type.
   * @returns {object}
   */
  function sassTraceBody(name, fn, top, launch, gpu) {
    const L = launch || {}, body = {};
    for (const key of Object.keys(L)) if (TRACE_PAGE_KEYS.indexOf(key) < 0) body[key] = L[key];
    body.name = name; body.function = fn;
    pressPatch(body, top);
    if (!("shmem" in body) && L.smem !== undefined && String(L.smem).trim() !== "")
      body.shmem = Number(L.smem);
    if (!("gpu_type" in body)) {
      if (L.gpu) body.gpu_type = L.gpu;
      else if (!L.gpuHeld && gpu) body.gpu_type = gpu;
    }
    return body;
  }

  async function sassTraceGet(body, opts) {
    if (!NAME) return null;
    let responseStatus = null;
    try {
      const resp = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/sass_trace_get", {
        method: "POST", headers: { "Content-Type": "application/json" }, signal: opts?.signal,
        body: JSON.stringify(Object.assign({ name: NAME }, body || {})) });
      responseStatus = resp.status;
      return await resp.json();
    } catch (e) {
      return {ok:false, stage:responseStatus == null ? "connection" : "response",
        error:responseStatus == null ? "Could not connect to the server: " + String(e.message || e)
          : "Stored SASS trace download interrupted or invalid (HTTP " + responseStatus + "). " + String(e.message || e)};
    }
  }

  function sassTracePressBody() {
    const fn = NAME ? FUNC() : null;
    const L = fn && window.LaunchPanel && LaunchPanel.paramsOf ? LaunchPanel.paramsOf("sass_trace") : null;
    if (!L) return null;
    const stack = (P && P.stack) || [];
    const body = expectOnScreen(sassTraceBody(NAME, fn, stack.length ? stack[stack.length - 1].id : 0, L,
                                              runGpuType()));
    const pinp = LaunchPanel.inputBody ? LaunchPanel.inputBody(L) : null;
    if (pinp && !("input" in body)) body.input = pinp;
    return body;
  }

  /**
   * Executes a live SASS trace capture (`/api/sass_trace`) on the active kernel.
   * @param {?object} opts Dispatch options carrying `launch`, `afterRun`, and `req`.
   * @returns {Promise<?object>}
   */
  async function runSassTrace(opts) {
    const L = (opts && opts.launch) || {};
    if (!canEdit() || busy) return null;
    const name = NAME, fn = FUNC();
    if (!fn) return null;
    const capture = OP()?.beginCapture?.("sasstrace", { afterRun: opts?.afterRun });
    const pgen = PGEN;
    const launchGen = window.LaunchPanel && LaunchPanel.generation
      ? LaunchPanel.generation() : null;
    const stack = P.stack || [];
    const top = stack.length ? stack[stack.length - 1].id : 0;
    busy = true; busyName = NAME; paintChip();
    const subjectWord = top ? "p" + top : "the original cubin";
    const w = L.warps || {};
    const warpWords = !L.warps ? "block 0's warps (up to 8)"
      : typeof L.warps === "string" ? "the warps " + esc(L.warps)
      : w.cta != null ? "block " + esc(String(w.cta)) + (w.warp === "all" ? "'s warps" : " warp " + esc(String(w.warp)))
      : "warps " + esc(String(w.first != null ? w.first : 0)) + ".." + esc(String((w.first || 0) + (w.count || 1) - 1));
    const what = L.reads === "none" ? "every write" : L.reads === "all" ? "every write and every register read"
      : "every write and each memory address";
    if (OP()) OP().showBusy('SASS trace: instrumenting ' + subjectWord + ' (a copy of the body records ' + what +
      (L.sass_blocks ? " of the __sass__ blocks' rows" : "") + ' in ' + warpWords +
      '), then base + traced run in one GPU dispatch&hellip;', {cancelId: L.cancel_id, startedAt: opts?.progressStartedAt});
    let r = null, responseStatus = null;
    try {
      const body = expectOnScreen(sassTraceBody(name, fn, top, L, runGpuType()));
      const pinp = (window.LaunchPanel && LaunchPanel.inputBody)
        ? LaunchPanel.inputBody(L) : null;
      if (pinp && !("input" in body)) body.input = pinp;
      Panes.withCancelId(body, L);
      const resp = await postPress("api/sass_trace", body);
      responseStatus = resp.status;
      r = await resp.json();
    } catch (e) {
      r = {ok:false, stage:responseStatus == null ? "connection" : "response",
        error:responseStatus == null ? "Could not connect to the server: " + String(e.message || e)
          : "SASS trace response interrupted or invalid (HTTP " + responseStatus + "). The capture may be saved; load it from stored runs. " + String(e.message || e)};
    }
    busy = false; paintChip();
    if (!OP()?.captureCurrent?.(capture) || (!window.AppLive?.look?.() &&
        (pgen !== PGEN || (launchGen !== null && launchGen !== LaunchPanel.generation()))))
      return { stale: true, payload: r };
    if (OP() && OP().showSassTrace) OP().showSassTrace(r, { top, fn, name, capture });
    announceResult("sass_trace", r, fn, opts?.req);
    if (!r || !r.ok) {
      return { payload: r, line: '<span class="badge bad">' +
               esc((r && (r.code || r.stage)) || "SASS trace failed") + "</span> " +
               esc((r && r.error) || "server unreachable") };
    }
    const s = (r.sasstrace && r.sasstrace.summary) || {};
    return { payload: r, line: "SASS trace: " + esc(s.headline || "recorded") };
  }

  async function fetchSassTracePage(q, opts) {
    if (q.export) {
      // an export (the map's CSV, §3e) is the whole reply, not a page
      const r = await sassTraceGet({ run_id: q.run_id, export: q.export }, opts);
      return r && r.ok ? r : { error: (r && r.error) || "server unreachable" };
    }
    const body = { run_id: q.run_id, offset: q.offset || 0, limit: q.limit || 1024 };
    if (q.warp != null) body.warp = q.warp;
    if (Array.isArray(q.lanes)) body.lanes = q.lanes;
    const r = await sassTraceGet(body, opts);
    return r && r.ok ? r.page : { error: (r && r.error) || "server unreachable" };
  }

  async function refreshSassTraceRuns() {
    if (!OP() || !OP().setSassTraceRuns) return;
    const name = NAME;
    const fn = FUNC();
    const capture = OP().beginRead("sasstraceList", { result: "sasstrace" });
    const r = await sassTraceGet(fn ? { list_only: true, function: fn } : { list_only: true });
    if (!OP().captureCurrent(capture) || name !== NAME || fn !== FUNC()) return;
    const mine = (x) => !fn || !x || !x.function || x.function === fn;
    OP().setSassTraceRuns(((r && r.ok && r.runs) || []).filter(mine),
      { name, capture, onLoad: (id, o) => loadSassTrace(id, o) });
  }

  /**
   * Loads a stored SASS trace by run id (or latest for current function) and displays it.
   * @param {?string} runId Stored run id, or null for the latest run.
   * @param {?object} o Load options (`auto`, `capture`).
   * @returns {Promise<?object>}
   */
  async function loadSassTrace(runId, o) {
    const name = NAME, fn = FUNC(), auto = !!(o && o.auto);
    let capture = o?.capture || OP().beginRead("sasstrace");
    const r = await sassTraceGet(runId ? { run_id: runId } : { function: fn });
    OP().finishRead(capture, !(r && r.ok));
    if (!OP().captureCurrent(capture)) return null;
    if (!(r && r.ok && OP() && OP().showSassTrace)) {
      if (r && !r.ok && !auto) kbrBanner("stored SASS trace could not be loaded: " + esc(r.error || ""));
      return r;
    }
    const rfn = r.function || fn;
    if (auto && (rfn !== fn || FUNC() !== fn)) return null;
    if (rfn && rfn !== FUNC()) {
      const selected = await OP().selectReadFunction(capture, rfn);
      if (selected === false) {
        kbrBanner(`stored SASS trace is of <b>${esc(rfn)}</b>, which this ` +
                  `artifact does not have — nothing loaded`);
        return r;
      }
      if (!selected || name !== NAME) return null;
      capture = selected;
    }
    OP().showSassTrace(r, { top: r.patch_id || 0, fn: rfn, name, run_id: r.run_id, clock: null, auto: auto,
                            stored: true, capture, seeded: r.seeded || null, created_at: r.created_at || null });
    return r;
  }
  // ==== SASSTRACE-END ========================================================

  window.SassEditSassTrace = {
    bind, sync, sassTraceBody, sassTraceGet, sassTracePressBody,
    runSassTrace, fetchSassTracePage, refreshSassTraceRuns, loadSassTrace,
  };
})();
