"use strict";
// Warp timeline (ktime) capture/load/progress, stored NCU profile loader, stored timing ledger, and runProfile.

(function () {
  const esc = Panes.esc;
  let _h = {};
  let DATA = null, LIVE = false, NAME = null, P = null, PGEN = 0;
  let busy = false, busyName = null;

  function sync(s) {
    ({ DATA, LIVE, NAME, P, PGEN, busy, busyName } = s);
  }
  function bind(h) { _h = h; sync(h.state()); }

  const OP = () => (window.OutputPane || null);
  const FUNC = () => { const f = document.getElementById("func"); return f ? f.value : null; };
  const canEdit = () => !!(Panes.allowRun() && LIVE && P && P.cubin);
  const readsStack = () => !!((Panes.allowRun() || Panes.preview()) && LIVE);
  const stackTop = () => _h.stackTop();
  const historyStatus = () => _h.historyStatus();
  const kbrBanner = (html) => _h.kbrBanner(html);
  const paintChip = () => { _h.setBusy(busy, busyName); _h.paintChip(); };
  const announceResult = (...a) => _h.announceResult(...a);
  const ownBuild = (...a) => _h.ownBuild(...a);
  const latestResult = (...a) => _h.latestResult(...a);
  const dropped = (...a) => _h.dropped(...a);
  const pressPatch = (...a) => window.SassEditPress.pressPatch(...a);
  const postPress = (...a) => window.SassEditPress.postPress(...a);
  const waitLine = (...a) => window.SassEditPress.waitLine(...a);
  const expectOnScreen = (...a) => window.SassEditPress.expectOnScreen(...a);
  const runGpuType = () => window.SassEditPress.runGpuType();

  /**
   * Builds the `/api/ktime` request payload from a launch bag.
   * @param {string} name Artifact name.
   * @param {string} fn Kernel symbol name.
   * @param {number} top Active patch id or 0.
   * @param {?object} launch Launch panel parameter bag.
   * @param {?string} gpu Default resolved GPU type.
   * @returns {object}
   */
  function ktimeBody(name, fn, top, launch, gpu) {
    const L = launch || {}, body = { name, function: fn };
    pressPatch(body, top);
    for (const key of ["plan", "plan_only", "grid", "block", "shmem", "gpu_type",
      "args", "input", "dims", "stored_launch", "persistent", "settle_ns",
      "capture_mode", "wait_shape", "exit_yield", "store_width", "store_cache", "homes", "latency", "timebase", "loops", "points", "quick", "warps", "max_shards",
      "schedule",          // the reported case: present only when the person chose another than the default
      "max_registers", "register_mode", "timeout", "total_timeout", "ring_bytes", "ring_storage", "ring_scope", "readback_bytes",
      "time"])
      if (Object.prototype.hasOwnProperty.call(L, key)) body[key] = L[key];
    if (!("shmem" in body) && L.smem !== undefined && String(L.smem).trim() !== "")
      body.shmem = Number(L.smem);
    if (!("gpu_type" in body)) {
      if (L.gpu) body.gpu_type = L.gpu;
      else if (!L.gpuHeld && gpu) body.gpu_type = gpu;
    }
    return body;
  }

  // ==== KTTRANSFER-BEGIN ====================================================
  function decodeKtimeColumns(node, n) {
    if (Object.prototype.hasOwnProperty.call(node, "constant")) return new Array(n).fill(node.constant);
    if (node.values) {
      if (node.values.length !== n) throw new Error("truncated timeline column");
      return node.values;
    }
    const object = Array.isArray(node.keys), rows = new Array(n);
    for (let i = 0; i < n; i++) rows[i] = object ? {} : [];
    for (let j = 0; j < node.columns.length; j++) {
      const values = decodeKtimeColumns(node.columns[j], n), key = object ? node.keys[j] : j;
      for (let i = 0; i < n; i++) {
        if (key === "__proto__") Object.defineProperty(rows[i], key, {value: values[i], enumerable: true, writable: true, configurable: true});
        else rows[i][key] = values[i];
      }
      for (const i of (node.missing && node.missing[j]) || []) delete rows[i][key];
    }
    return rows;
  }
  function decodeKtimeReply(reply) {
    const wire = reply && reply.ktime_wire;
    if (!wire) return reply;
    if (wire.format !== "columns-v1" || !Number.isSafeInteger(wire.count) || wire.count < 0)
      throw new Error("unsupported timeline transport");
    reply.ktime = {...wire.document, warps: decodeKtimeColumns(wire.warps, wire.count)};
    delete reply.ktime_wire;
    return reply;
  }
  // Count the decompressed stream: Content-Length counts gzip bytes.
  async function readKtimeResponse(resp, progress) {
    const update = progress || (() => {});
    let reply, received = 0;
    if (!resp.body || typeof resp.body.getReader !== "function") {
      update({stage: "receiving timeline"});
      reply = await resp.json();
    } else {
      const reader = resp.body.getReader(), decoder = new TextDecoder(), parts = [];
      const total = Number(resp.headers.get("X-JSON-Bytes")) || 0;
      let last = 0;
      update({stage: "receiving timeline", received, total});
      try {
        for (;;) {
          const {done, value} = await reader.read();
          if (done) break;
          parts.push(decoder.decode(value, {stream: true}));
          received += value.byteLength;
          if (Date.now() - last >= 100) {
            update({stage: "receiving timeline", received, total}); last = Date.now();
          }
        }
      } finally { reader.releaseLock(); }
      parts.push(decoder.decode());
      update({stage: "decoding timeline", received, total});
      await new Promise(resolve => setTimeout(resolve, 0));
      reply = JSON.parse(parts.join(""));
    }
    if (typeof BuildProfile !== "undefined" && BuildProfile && BuildProfile.bodyDone) BuildProfile.bodyDone(resp, reply);
    update({stage: "preparing timeline"});
    await new Promise(resolve => setTimeout(resolve, 0));
    const out = decodeKtimeReply(reply);
    // The capture's JSON bytes as received, for the Overview card. Not enumerable, so it is never stored or sent;
    // OutputPane's acceptResult moves it into the result's context before its clone drops it.
    if (received > 0 && out && out.ktime && typeof out.ktime === "object")
      Object.defineProperty(out.ktime, "receivedBytes", {value: received, configurable: true});
    return out;
  }
  function ktimeTransferWords(state) {
    const pct = state.total > 0 ? " · " + Math.min(100, Math.floor(100 * (state.received || 0) / state.total)) + "%" : "";
    const bytes = state.received > 0 ? " · " + (state.received / 1048576).toFixed(1) + " MB decoded" : "";
    return "Warp timeline: " + state.stage + pct + bytes;
  }
  function ktimeTransferLine(state, elapsedMs) {
    return KElapsed.wait(esc(ktimeTransferWords(state)), performance.now() - elapsedMs);
  }
  // ==== KTTRANSFER-END ======================================================

  /**
   * Executes a Warp timeline (`/api/ktime`) capture or plan preview for the current kernel.
   * @param {?object} opts Dispatch options including `launch`, `resume`, and `afterRun`.
   * @returns {Promise<?object>}
   */
  async function runKtime(opts) {
    const L = (opts && opts.launch) || {}, preview = L.plan_only === true;
    const ready = preview ? Panes.statusSync() && LIVE && P && P.cubin : canEdit();
    if (!ready || busy) return null;
    const name = NAME, fn = FUNC();
    if (!fn) return null;
    const capture = OP()?.beginCapture?.("ktime", { afterRun: opts?.afterRun });
    const pgen = PGEN;
    const launchGen = window.LaunchPanel && LaunchPanel.generation
      ? LaunchPanel.generation() : null;
    const top = Number.isInteger(opts?.resume?.patch_id) ? opts.resume.patch_id
      : opts && Number.isInteger(opts.top) ? opts.top : stackTop();
    busy = true; busyName = NAME; paintChip();
    const subjectWord = top ? "p" + top : "the original cubin";
    const clocks = window.LaunchPanel && LaunchPanel.ktimeClocksText
      ? LaunchPanel.ktimeClocksText(L) : "clock reads around every wait";
    const what = preview || !OP() ? "" : opts?.progress ? 'Warp timeline&hellip;' : 'Warp timeline: instrumenting ' + subjectWord +
      ' (' + esc(clocks) + '), then base + shards in one GPU dispatch&hellip;';
    const spin = !preview && OP() ? OP().showBusy(what, {step: true, cancelId: L.cancel_id, startedAt: opts?.progressStartedAt}) : null;
    const progress = (typeof ktProgressPaint === "function") ? ktProgressPaint : null;
    const t0 = opts?.progressStartedAt ?? performance.now();
    if (!preview && progress && document.querySelector("#ktProgress .badge.bad")) progress("");
    let r = null, responseStatus = null;
    try {
      const body = expectOnScreen(ktimeBody(name, fn, top, L, runGpuType()));
      if (typeof readKtimeResponse === "function") body.warp_format = "columns-v1";
      const pinp = (window.LaunchPanel && LaunchPanel.inputBody)
        ? LaunchPanel.inputBody(L) : null;
      if (pinp && !("input" in body)) body.input = pinp;
      Panes.withCancelId(body, L);
      const resp = await postPress("api/ktime", body, waitLine(spin, what), opts?.resume);
      responseStatus = resp.status;
      const replied = performance.now();
      r = typeof readKtimeResponse === "function"
        ? await readKtimeResponse(resp, spin != null ? s => {
          if (performance.now() - replied >= 400) OP().advanceBusy?.(ktimeTransferWords(s), spin);
        } : null)
        : await resp.json();
    } catch (e) {
      r = {ok:false, stage:responseStatus == null ? "connection" : "response",
        error:responseStatus == null ? "Could not connect to the server: " + String(e.message || e)
          : "Warp timeline response interrupted or invalid (HTTP " + responseStatus + "). The capture may be saved; load it from stored runs. " + String(e.message || e)};
    }
    if (!preview && progress) progress(ktimeStageReport(r, performance.now() - t0));
    busy = false; paintChip();
    if (!OP()?.captureCurrent?.(capture) || (!window.AppLive?.look?.() &&
        (pgen !== PGEN || (launchGen !== null && launchGen !== LaunchPanel.generation()))))
      return { stale: true, payload: r };
    if (preview) return { payload: r };
    if (OP() && OP().showKtime) OP().showKtime(r, { top, fn, name, capture });
    announceResult("ktime", r, fn, opts?.req);
    if (!r || !r.ok) {
      return { payload: r, line: '<span class="badge bad">' +
               esc((r && (r.code || r.stage)) || "Warp timeline failed") + "</span> " +
               esc((r && r.error) || "server unreachable") };
    }
    return { payload: r, line: "Warp timeline: " + esc((r.summary && r.summary.headline) || "measured") };
  }

  // ==== KTPROG-BEGIN ========================================================
  const KT_SECS = ms => window.KElapsed?.format(ms) || "";
  function phaseRows(t) {
    const src = t && Array.isArray(t.phases) ? t.phases : [];
    const out = src.filter(r => r && typeof r === "object").map(r => Object.assign({}, r));
    const totals = new Map();
    out.forEach(r => { if (!r.remote) totals.set(r.name, (totals.get(r.name) || 0) + (r.ms || 0)); });
    totals.forEach((ms, name) => out.push({ name, sub: null, ms, total: true }));
    return out;
  }
  function stageTableHtml(t, open, elapsedMs, rest) {
    const rows = phaseRows(t);
    if (!rows.length) return "";
    const secs = (ms) => (Math.max(0, ms || 0) / 1000).toFixed(2) + " s";
    const totals = rows.filter(r => r.total), totalOf = new Map(totals.map(r => [r.name, r]));
    const steps = new Map(), lastAt = new Map();
    rows.forEach((r, i) => {
      if (r.total) return;
      lastAt.set(r.name, i);
      if (!r.remote) steps.set(r.name, (steps.get(r.name) || 0) + 1);
    });
    const body = rows.map((r, i) => r.total ? ""
      : `<tr${r.remote ? ' class="kt-stage-remote"' : ""}><td>${esc(r.name)}</td>`
        + `<td>${esc(r.sub || "")}${r.remote ? " (boundary clock)" : ""}${r.open ? " (still open)" : ""}</td>`
        + `<td>${secs(r.ms)}</td></tr>`
        + (lastAt.get(r.name) === i && steps.get(r.name) > 1 && totalOf.has(r.name)
          ? `<tr class="kt-stage-total"><td>${esc(r.name)} total</td><td></td><td>${secs(totalOf.get(r.name).ms)}</td></tr>`
          : "")).join("");
    const covered = totals.reduce((sum, r) => sum + r.ms, 0);
    const total = Number.isFinite(elapsedMs) ? elapsedMs : covered;
    const head = `${secs(total)} total`;
    const left = rest && total - covered >= 10
      ? `<tr class="kt-stage-rest"><td>other</td><td>outside these phases</td><td>${secs(total - covered)}</td></tr>` : "";
    return `<details class="kt-stages"${open ? " open" : ""}><summary>stage breakdown · ${head}</summary>`
      + `<table class="kt-stage-table"><thead><tr><th>phase</th><th>step</th><th>wall</th></tr></thead>`
      + `<tbody>${body}${left}</tbody></table></details>`;
  }
  function ktimeStageReport(r, elapsedMs) {
    if (!r) return '<span class="badge bad">Warp timeline</span> server unreachable after ' + KT_SECS(elapsedMs);
    if (r.ok) return stageTableHtml(r.timings, false, elapsedMs, true);
    const p = r.progress;
    if (p && p.stage) {
      return '<span class="badge bad">stopped</span> during <b>' + esc(p.stage) + "</b>" +
        (p.sub ? " — " + esc(p.sub) : "") + " (" + KT_SECS(p.stage_ms) + " in that step, " +
        KT_SECS(p.elapsed_ms != null ? p.elapsed_ms : elapsedMs) + " total)" +
        stageTableHtml({ phases: p.phases || [] }, true, p.elapsed_ms ?? elapsedMs);
    }
    return stageTableHtml(r.timings, true, elapsedMs);
  }
  // ==== KTPROG-END ==========================================================
  const KT_PROGRESS_CSS = `
.op-ktprogress { padding: 2px 6px; font-size: max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1))); }
.op-ktprogress .kt-stages { color: var(--muted); }
.op-ktprogress .kt-stages summary { cursor: pointer; }
.op-ktprogress .kt-stage-table { border-collapse: collapse; margin: 2px 0; }
.op-ktprogress .kt-stage-table th, .op-ktprogress .kt-stage-table td { text-align: left; padding: 0 10px 0 0; font-weight: normal; white-space: nowrap; }
.op-ktprogress .kt-stage-table td:last-child { text-align: right; font-variant-numeric: tabular-nums; }
.op-ktprogress .kt-stage-remote td:first-child { padding-left: 14px; }
.op-ktprogress .kt-stage-total td { border-top: 1px solid var(--border); font-weight: bold; }
`;
  let KT_PROGRESS_CSS_DONE = false;
  function ktProgressPaint(html) {
    const el = document.getElementById("ktProgress");
    if (!el) return;
    if (!KT_PROGRESS_CSS_DONE && window.Panes && Panes.injectCss) {
      Panes.injectCss("ktProgressCss", KT_PROGRESS_CSS);
      KT_PROGRESS_CSS_DONE = true;
    }
    el.innerHTML = html || "";
  }

  // ==== KTLOAD-BEGIN ========================================================
  async function ktimeGet(body, options) {
    if (!NAME) return null;
    let responseStatus = null;
    try {
      const resp = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/ktime_get", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(Object.assign({ name: NAME },
          typeof readKtimeResponse === "function" ? {warp_format: "columns-v1"} : {}, body || {})),
        ...(options && options.signal ? {signal: options.signal} : {}) });
      responseStatus = resp.status;
      return typeof readKtimeResponse === "function"
        ? await readKtimeResponse(resp, options && options.progress) : await resp.json();
    } catch (e) {
      return {ok:false, stage:responseStatus == null ? "connection" : "response",
        error:responseStatus == null ? "Could not connect to the server: " + String(e.message || e)
          : "Stored Warp timeline download interrupted or invalid (HTTP " + responseStatus + "). Retry loading the stored run. " + String(e.message || e)};
    }
  }

  async function loadKtime(runId, opts) {
    const auto = !!(opts && opts.auto);
    const name = NAME, fn = FUNC(), started = performance.now();
    let capture = OP().beginRead("ktime");
    const progress = typeof ktProgressPaint === "function" ? state => {
      if (OP().captureCurrent(capture)) ktProgressPaint(ktimeTransferLine(state, performance.now() - started));
    } : null;
    if (progress) progress({stage: "loading stored timeline"});
    const r = await ktimeGet(runId ? { run_id: runId } : { function: fn },
      {signal: capture.signal, progress});
    OP().finishRead(capture, !(r && r.ok));
    if (!OP().captureCurrent(capture)) return null;
    if (progress) ktProgressPaint(r && r.ok ? ktimeStageReport(r, performance.now() - started)
      : '<span class="badge bad">load failed</span> ' + esc(r && r.error || "No timeline response"));
    if (!(r && r.ok && OP() && OP().showKtime)) return r;
    if (auto && (fn !== FUNC() || (r.function && r.function !== fn))) return null;
    const rfn = r.function || fn;
    if (rfn && rfn !== FUNC()) {
      const selected = await OP().selectReadFunction(capture, rfn);
      if (selected === false) {
        kbrBanner(`stored Warp timeline is of <b>${esc(rfn)}</b>, which this ` +
                  `artifact does not have — nothing loaded`);
        return r;
      }
      if (!selected || name !== NAME) return null;
      capture = selected;
    }
    const active = historyStatus().active || 0;
    const ran = r.patch_id || 0;
    const pname = (p) => (p ? `patch p${p}` : "the original cubin");
    const stale = ran !== active
      ? `measured on ${pname(ran)}; the stack is now at ${pname(active)}, ` +
        `so these rows may have moved`
      : null;
    OP().showKtime(r, { fn: rfn, name, run_id: r.run_id, top: ran, stale, clock: null,
                        stored: true, auto, capture, seeded: r.seeded || null, created_at: r.created_at || null });
    return r;
  }
  // ==== KTLOAD-END ==========================================================

  async function refreshKtimeRuns() {
    if (!OP() || !OP().setKtimeRuns) return;
    const name = NAME;
    const ticket = OP().ktimeRunsTicket ? OP().ktimeRunsTicket() : null;
    const fn = FUNC();
    const r = await ktimeGet(fn ? {list_only: true, function: fn} : {list_only: true});
    if (name !== NAME || fn !== FUNC()) return;
    if (r && !(r.ok && Array.isArray(r.runs))) {
      OP().setKtimeRuns(null, { onLoad: (id) => loadKtime(id), ticket, name,
        failed: String(r.error || r.stage || "the reply carried no run list") });
      return;
    }
    const mine = (x) => !fn || !x || !x.function || x.function === fn;
    OP().setKtimeRuns(((r && r.runs) || []).filter(mine),
                      { onLoad: (id) => loadKtime(id), ticket, name });
  }

  function storedProfileReply(r) {
    const rec = (r && r.record) || {};
    return { ok: true, stage: "stored", stored: true, name: r.name, function: r.function,
             run_id: r.run_id, version_id: r.version_id, patch_id: r.patch_id,
             cubin_sha256: r.cubin_sha256, created_at: r.created_at, launch: r.launch,
             runner: r.runner, gpu: r.gpu, report: r.report, source: r.source,
             profile_record: rec, seeded: r.seeded,
             measured_version_id: r.measured_version_id || rec.measured_version_id,
             measured_from: r.measured_from || rec.measured_from,
             ncu: { summary: r.ncu_summary || rec.summary || {}, metrics: rec.metrics || {},
                    clock: rec.clock } };
  }

  async function loadStoredProfile(picked) {
    const name = NAME, fn = FUNC();
    const shown = () => !picked && OP().hasProfileFor && OP().hasProfileFor(name, fn);
    if (!name || !fn || !OP() || !OP().showProfile || shown()) return null;
    const lookRun = picked || (OP().lookRunId ? OP().lookRunId("profile") : undefined);
    if (lookRun === null) return null;
    const key = name + "\u00b7" + fn + (lookRun ? "\u00b7" + lookRun : "");
    const capture = OP().beginRead("profile", { once: true, key });
    if (!capture) return null;
    let r = null;
    try {
      const resp = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("api/profile_get", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(lookRun ? { name, function: fn, run_id: lookRun } : { name, function: fn }) });
      r = await resp.json();
    } catch (e) { r = null; }
    const isDropped = !(r && r.ok) || !OP().captureCurrent(capture) || name !== NAME || fn !== FUNC();
    OP().finishRead(capture, isDropped);
    if (isDropped) return r;
    if (shown()) return r;
    if (!picked && OP().busyToken && OP().busyToken() !== null) { OP().finishRead(capture, true); return r; }
    OP().showProfile(storedProfileReply(r), { name, fn, top: r.patch_id || 0, stored: true, clock: null, capture });
    return r;
  }

  /**
   * Returns whether a timing ledger record represents a valid self-timing of `fn`.
   * @param {object} e Bench ledger entry.
   * @param {string} fn Target kernel function name.
   * @returns {boolean}
   */
  function ledgerTimed(e, fn) {
    if (!e || typeof e !== "object" || e.function !== fn) return false;
    if (e.side === "ref" || e.ref_version_id || e.mode === "pair") return false;
    if (e.outcome && /^(fail|differ|error)$/.test(e.outcome)) return false;
    const med = typeof e.median_us === "number" ? e.median_us : (typeof e.median_ms === "number" ? e.median_ms * 1000 : null);
    return e.outcome === "timing_withheld" || typeof e.timing_withheld === "string" || med > 0;
  }

  function storedTimingEntry(ledger, fn, top, sameBuild) {
    const es = (ledger && Array.isArray(ledger.entries)) ? ledger.entries : [];
    let best = null;
    for (const e of es) {
      if (!ledgerTimed(e, fn) || (e.patch_id || 0) !== (top || 0) || e.measured_from === "look") continue;
      if (typeof sameBuild === "function" && !sameBuild(e)) continue;
      if (!best || (typeof e.t === "number" ? e.t : 0) >= (typeof best.t === "number" ? best.t : 0)) best = e;
    }
    return best;
  }

  function onThisBuild(e) {
    const v = e && e.version_id && window.AppLive && AppLive.versionById
      ? AppLive.versionById(e.version_id) : null;
    const cub = DATA && DATA.cubin_sha256;
    return !!(v && cub && v.hashes && v.hashes.cubin_sha256 === cub);
  }

  async function loadStoredTiming() {
    const name = NAME, fn = FUNC();
    if (!Panes.statusSync() || !name || !fn || !OP() || !OP().showStoredTiming) return null;
    if (!LIVE) return null;
    if (readsStack() && !P) return null;
    const top = stackTop(), key = name + "\u00b7" + fn + "\u00b7" + top;
    const capture = OP().beginRead("timing", { once: true, key });
    if (!capture) return null;
    OP().setTimingLoading(true, { capture, clear: true });
    const t = await Panes.benchLedger({ name, function: fn });
    if (!OP().captureCurrent(capture)) return null;
    if (top !== stackTop()) { OP().forgetRead("timing"); return null; }
    if (t.pending) {
      OP().setTimingLoading(false, { capture });
      OP().forgetRead("timing");
      return null;
    }
    const entries = t.ok && t.json && Array.isArray(t.json.entries) ? t.json.entries : [];
    const e = storedTimingEntry({ entries }, fn, top, onThisBuild);
    const ver = (id) => window.AppLive && AppLive.versionById ? AppLive.versionById(id) : null;
    if (!e && entries.some((x) => x && x.function === fn && (x.patch_id || 0) === top &&
                           x.version_id && !ver(x.version_id))) OP().finishRead(capture, true);
    OP().showStoredTiming(e, { name, fn, capture });
    return e;
  }

  /**
   * Executes an Nsight Compute (`/api/profile`) replay on the active cubin.
   * @param {?object} opts Dispatch options carrying `launch`, `phase_a`, and `resume`.
   * @returns {Promise<?object>}
   */
  async function runProfile(opts) {
    if (!canEdit() || busy) return null;
    const name = NAME, fn = FUNC();
    if (!fn) return null;
    let capture = OP()?.beginCapture?.("profile", { afterRun: opts?.afterRun });
    const stack = P.stack || [];
    const phaseA = !!(opts && opts.phase_a);
    const sent = opts?.resume && Number.isInteger(opts.resume.patch_id) ? opts.resume.patch_id : null;
    const top = sent !== null ? sent : (!phaseA && stack.length) ? stack[stack.length - 1].id : 0;
    const L = (opts && opts.launch) || {};
    const mode = L.profmode || "metrics";
    busy = true; busyName = NAME; paintChip();
    const what = 'NCU-profiling ' + (phaseA ? "the fresh (phase-A) build" : (top ? "p" + top : "the original cubin")) +
      ' on the GPU (replay passes &mdash; slower than a run)&hellip;';
    const spin = OP() && OP().showBusy(what, {cancelId: L.cancel_id, startedAt: opts?.progressStartedAt});
    let r = null, status = 0, runId = null, resent = false;
    try {
      const body = { name, function: fn };
      if (phaseA) body.phase_a = true;
      else pressPatch(body, top);
      if (L.grid) body.grid = L.grid;
      if (L.block) body.block = L.block;
      if (L.smem !== undefined && String(L.smem).trim() !== "")
        body.shmem = parseInt(L.smem, 10) || 0;
      if (L.gpu) body.gpu_type = L.gpu;
      else if (!L.gpuHeld) {
        const rgt = runGpuType();
        if (rgt) body.gpu_type = rgt;
      }
      if (L.args && Object.keys(L.args).length) body.args = L.args;
      const pinp = (window.LaunchPanel && LaunchPanel.inputBody)
        ? LaunchPanel.inputBody(L) : null;
      if (pinp) body.input = pinp;
      if (L.stored_launch === false) body.stored_launch = false;
      if (mode !== "metrics") body.profile = mode;
      // the NCU card's "Count instructions": mode metrics with the group's metrics (ncusource.js offersHtml)
      if (Array.isArray(L.profmetrics) && L.profmetrics.length) {
        body.profile = "metrics";
        body.metrics = L.profmetrics.slice();
      }
      // the card's "Try the full profile": a 'timeout' asks for the full set, which the serve's memory of an
      // unfinished one never holds (profile_ops._remembered_cut)
      if (L.proftimeout > 0) body.timeout = L.proftimeout;
      if (L.clock) body.clock_control = L.clock;
      if (L.measclk) body.measure_clock = true;
      if (L.cache) body.cache_control = L.cache;
      if (L.report) body.report = true;
      expectOnScreen(body);
      Panes.withCancelId(body, L);
      const resp = await postPress("api/profile", body, waitLine(spin, what), opts?.resume);
      status = resp.status; runId = resp.runId; resent = !!resp.rateResent;
      r = await resp.json();
    } catch (e) { r = null; }
    busy = false; paintChip();
    if (phaseA && !resent && status >= 400 && status < 500 && r && r.stage === "request" && !runId &&
        !(status === 429 && Panes.withCancelId({}, L).cancel_id && PanesBase.tooFast(429, r)))
      return null;
    if (phaseA && !resent && ((r && (r.code || r.stage)) === "phase_a_gone")) return null;
    if (!OP()?.captureCurrent?.(capture) && !(capture = ownBuild(capture, opts, name, fn))) {
      dropped(spin, "NCU profile");
      return phaseA ? { stale: true } : undefined;
    }
    const ran = !phaseA && r && Number.isInteger(r.patch_id) ? r.patch_id : top;
    if (OP()) OP().showProfile(r, { top: ran, fn, name, capture });
    const latest = latestResult(opts);
    if (latest) announceResult("ncu", r, fn, opts?.req);
    const stale = latest ? {} : { stale: true };
    if (!r || !r.ok) {
      return { payload: r, ...stale, line: '<span class="badge bad">' +
               esc((r && r.stage) || "profile failed") + "</span> " +
               esc((r && r.error) || "server unreachable") };
    }
    return { payload: r, ...stale, line: "profiled " + (ran ? "p" + ran : "the original cubin") };
  }

  window.SassEditKtime = {
    bind, sync, ktimeBody, decodeKtimeColumns, decodeKtimeReply, readKtimeResponse,
    ktimeTransferWords, ktimeTransferLine, runKtime, phaseRows, stageTableHtml,
    ktimeStageReport, ktProgressPaint, ktimeGet, loadKtime, refreshKtimeRuns,
    storedProfileReply, loadStoredProfile, ledgerTimed, storedTimingEntry,
    onThisBuild, loadStoredTiming, runProfile,
  };
})();
