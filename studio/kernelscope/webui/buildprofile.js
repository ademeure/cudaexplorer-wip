"use strict";
// One clock per dispatch: every verb starts one at click time and ends it when the result pane has painted and the
// follow-up legs are done, on the browser's monotonic clock. Server durations are nested evidence, never subtracted to
// invent a "wire" row. launchpane.js owns it (dispatch() at click, painted() when drawn); liveedit.js's start()/finish()
// are milestones inside it, or a dispatch of their own alone. Every request goes through fetch() below.
// A dispatch settles after painted(), once nothing is open (request, span, patch window) and nothing has happened for
// QUIET_MS; the end is the last activity. A request in flight is a real wait however long (137 s seen under load). DOM
// chatter alone closes at SETTLE_CAP_MS at its last activity; a request that never returns closes at HARD_CAP_MS at the
// cap; both set timed_out. Status polls and the clock's own data-e2e-clock writes are not activity.
(function (root, factory) {
  const api = factory(root);
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.BuildProfile = api;
})(typeof window !== "undefined" ? window : globalThis, function (root) {
  const CAP = 256;
  // Tunable for the node harness (configure()).
  let QUIET_MS = 400;            // nothing for this long = the dispatch is done
  let SETTLE_CAP_MS = 60000;     // DOM chatter that never goes quiet is closed here
  let HARD_CAP_MS = 15 * 60000;  // ...and a request that never returns, here
  const KEEP = 8;                // settled dispatches kept for late repaints
  const POLL = /\/api\/(status|lanes)$/; // a poll is not work the person waits for (livestatus.js probeWait)
  // Nor is a prefetch (X-KScope-Prefetch: the SASS editor's dump of the kernel on screen, for an editor not open yet):
  // it never joins a dispatch, so a build's panes never wait for it.
  const prefetch = (opts) => {
    const h = opts && opts.headers;
    const v = !h ? null : typeof h.get === "function" ? h.get("X-KScope-Prefetch")
      : h["X-KScope-Prefetch"] ?? h["x-kscope-prefetch"];
    return String(v || "").trim() === "1";
  };
  // The first matching request is the primary leg.
  const PRIMARY = {
    run: /\/api\/(sassrun|project_run)$/, time: /\/api\/(sassrun|project_run)$/,
    trace: /\/api\/(trace|project_trace)$/, profile: /\/api\/profile$/,
    ktime: /\/api\/ktime$/, build: /\/api\/(recompile|project_build|rebuild)$/,
  };
  // Reply-driven milestones: which leg a reply closes, by its path.
  const LEG = [
    [/\/api\/(recompile|project_build|rebuild)$/, (v) => (v && v.upgrade_token) ? "compiled" : "built"],
    // only a proof that passed is "verified": not an error, a wait, a proof that found the SASS differs, nor the save of
    // a build of the source as written (verify "off"), which proves nothing
    [/\/api\/(recompile_upgrade|project_build_upgrade)$/, (v) => provedOk(v) ? "verified" : null],
    [/\/api\/inline_sass$/, () => "patched"],
    [/\/api\/(sassrun|project_run)$/, () => "reply"],
    [/\/api\/(trace|project_trace|profile|ktime)$/, () => "reply"],
  ];
  // A verbatim or quick build's reply carries its artifact's verified and identical (recompile_persist.py), which no proof
  // earned: its verify_mode "off" or "quick" says so (livestatus.js builtAsWritten).
  const provedOk = (v) => !!v && v.ok === true && v.verified === true && v.identical !== false &&
    v.verify_mode !== "off" && v.verify_mode !== "quick";
  let active = null, lastProfile = null, SEQ = 0;
  const kept = [];               // settled sessions, newest last
  const perf = root.performance || { now: () => Date.now() };
  const now = () => perf.now();
  const finite = v => typeof v === "number" && Number.isFinite(v);
  const round = v => Math.round(v * 1000) / 1000;
  const offset = (s, t) => round(Math.max(0, t - s.start));
  const esc = (typeof escHtml === "function") ? escHtml
    : (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  function fmtClock(ms) {
    if (!finite(ms)) return "?";
    ms = Math.max(0, ms);
    return ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(1) + " s";
  }
  // The trigger's epoch time too, so the wall-clock instants line up with the serve and kbox journals, where "+795 ms" does not.
  function epochOf(perfMs) {
    const origin = finite(perf.timeOrigin) ? perf.timeOrigin : (Date.now() - now());
    return origin + perfMs;
  }
  // Local time; the hours ride along because a session spans them.
  function fmtWall(epochMs) {
    if (!finite(epochMs)) return "?";
    const d = new Date(epochMs);
    const two = (v) => String(v).padStart(2, "0");
    return two(d.getHours()) + ":" + two(d.getMinutes()) + ":" + two(d.getSeconds()) +
      "." + String(d.getMilliseconds()).padStart(3, "0");
  }
  function pathOf(url) {
    try {
      // No query strings, credentials, gateway mount prefix or bodies in the downloadable profile.
      const path = new URL(url, root.location?.href || "http://localhost/").pathname;
      const match = path.match(/\/(api|data)\/.*$/);
      return match ? match[0] : path.split("/").pop();
    } catch (_) { return "request"; }
  }
  function add(s, list, row) {
    if (s[list].length < CAP) s[list].push(row);
    else s.truncated = true;
  }

  // last: the latest moment the person could be waiting on; the settle check runs QUIET_MS after it.
  function touch(s, t) {
    if (!s || s.end != null) return;
    const at = finite(t) ? t : now();
    if (at > s.last) s.last = at;
    arm(s);
  }
  function arm(s) {
    if (s.end != null || !s.primaryDone) return;
    if (s.timer != null) return;
    const wait = Math.max(50, QUIET_MS - (now() - s.last));
    s.timer = setTimeout(() => { s.timer = null; check(s); }, wait);
  }
  function inflight(s) {
    let n = 0;
    for (const r of s.requests) if (r.end_ms == null) n++;
    return n;
  }
  function openSpans(s) {
    let n = 0;
    for (const r of s.spans) if (r.ms == null) n++;
    return n;
  }
  function check(s) {
    if (s.end != null || !s.primaryDone) return;
    const t = now();
    const idle = t - s.last;
    const blocked = inflight(s) > 0 || openSpans(s) > 0 || s.phases > 0;
    if (!blocked && idle >= QUIET_MS) { close(s, s.last, false); return; }
    // The settle cap counts from the moment nothing was open, so a long request never eats the window.
    if (blocked) s.freeSince = null;
    else if (s.freeSince == null) s.freeSince = t;
    if (!blocked && t - s.freeSince >= SETTLE_CAP_MS) { close(s, s.last, true); return; }
    // Close at now: the person waited this long. The open request keeps end_ms null and timed_out says the number is a floor.
    if (blocked && t - s.primaryAt >= HARD_CAP_MS) { close(s, t, true); return; }
    if (!blocked) { arm(s); return; }
    // The safety net for a span or phase that closes without a touch.
    s.timer = setTimeout(() => { s.timer = null; check(s); }, QUIET_MS);
  }
  function resource(s, e) {
    if (e.startTime < s.start) return;
    if (e.entryType === "longtask") {
      add(s, "long_tasks", {at_ms: offset(s, e.startTime), ms: round(e.duration)});
      touch(s, e.startTime + e.duration);
      return;
    }
    if (e.entryType !== "resource" || !/\/(api|data)\//.test(e.name)) return;
    const d = (a, b) => a > 0 && b >= a ? round(b - a) : null;
    add(s, "resources", {
      name: pathOf(e.name), at_ms: offset(s, e.startTime), ms: round(e.duration),
      dns_ms: d(e.domainLookupStart, e.domainLookupEnd),
      connect_ms: d(e.connectStart, e.connectEnd),
      tls_ms: d(e.secureConnectionStart, e.connectEnd),
      request_to_first_byte_ms: d(e.requestStart, e.responseStart),
      download_ms: d(e.responseStart, e.responseEnd),
      transfer_bytes: e.transferSize, encoded_bytes: e.encodedBodySize,
      decoded_bytes: e.decodedBodySize
    });
    // Resource Timing observes the whole page, including unrelated rebuilds and prefetches.
    // Keep its transport evidence, but only fetch's explicit owner and pane paints advance the clock.
  }
  // A pane painting after the last reply is time the person waited. Attribute flips are not counted.
  const WATCH = ["#outputPane", "#edStatus", "#sass", "#waveGrid", "#ktProgress", "#lxResult", "#h5Pane"];
  // A launch dispatch with no request this long after its click is a leak (a refused press), not a live click.
  let JOIN_STALE_MS = 30000;     // tunable for the node harness (configure())
  // One row per (host, moment) so a stage can be told from the UI change it caused.
  const UI_COALESCE_MS = 16;
  function noteUi(s, host, t) {
    const at = offset(s, finite(t) ? t : now());
    const last = s.ui.length ? s.ui[s.ui.length - 1] : null;
    if (last && last.host === host && at - last.at_ms <= UI_COALESCE_MS) { last.end_ms = at; return; }
    add(s, "ui", {host, at_ms: at, end_ms: at});
  }
  function watchDom(s) {
    const doc = root.document;
    if (!doc || typeof root.MutationObserver !== "function" || !doc.body) return;
    try {
      const hosts = WATCH.map(sel => [sel, doc.querySelector(sel)]).filter(h => h[1]);
      if (!hosts.length) return;
      s.mo = new root.MutationObserver(list => {
        if (s.end != null) return;
        let any = false;
        for (const mu of list) {
          const n = mu.target && mu.target.nodeType === 3 ? mu.target.parentNode : mu.target;
          // the profiler's own writes (its chips, and a bar redrawn for another dispatch) are the report
          if (n && n.closest && n.closest("[data-e2e-clock], [data-e2e-bar], .ks-elapsed, .ed-ms, .op-busy-clock")) continue;
          const h = hosts.find(x => x[1] === n || (x[1].contains && n && x[1].contains(n)));
          noteUi(s, h ? h[0] : "result", now());
          any = true;
        }
        if (any) touch(s);
      });
      for (const [, h] of hosts) s.mo.observe(h, { subtree: true, childList: true, characterData: true });
    } catch (_) { s.mo = null; }
  }
  // The patch window (liveedit.js announceInlineSassPhase) keeps the build's dispatch open. One window, owned by the
  // newest patch: liveedit sends no end for a superseded patch, so a count would stay open until HARD_CAP.
  let phasesWired = false;
  function wirePhases() {
    if (phasesWired || !root.document || !root.document.addEventListener) return;
    phasesWired = true;
    root.document.addEventListener("kscope:inline-sass-patching", (e) => {
      const s = active;
      if (!s || s.end != null) return;
      const phase = e && e.detail && e.detail.phase;
      if (phase === "start") { s.phases = 1; touch(s); }
      else if (phase === "end") {
        s.phases = 0;
        mark("patched", { replace: true });
        touch(s);
      }
    });
  }

  // ------------------------------------------------------------ sessions
  function newSession(at, verb, owner, trigger) {
    const start = finite(at) ? at : now();
    const s = {id: ++SEQ, verb: verb || "", owner: owner || "launch", start,
               start_epoch_ms: epochOf(start), trigger: String(trigger || ""), ui: [],
               requests: [], spans: [], resources: [], long_tasks: [], marks: [],
               truncated: false, last: start, primary: null, primaryDone: false,
               primaryAt: null, freeSince: null, painted_ms: null, phases: 0, end: null,
               timed_out: false, superseded: false, result: null, waiters: [],
               timer: null, mo: null, observer: null};
    try {
      s.observer = new root.PerformanceObserver(list => {
        for (const e of list.getEntries()) resource(s, e);
      });
      s.observer.observe({entryTypes: ["resource", "longtask"]});
    } catch (_) { /* Resource Timing and Long Tasks are optional evidence. */ }
    watchDom(s);
    wirePhases();
    return s;
  }
  function teardown(s) {
    if (s.timer != null) { clearTimeout(s.timer); s.timer = null; }
    if (s.observer) {
      try { for (const e of s.observer.takeRecords()) resource(s, e); } catch (_) { /* none */ }
      try { s.observer.disconnect(); } catch (_) { /* gone */ }
    }
    if (s.mo) { try { s.mo.disconnect(); } catch (_) { /* gone */ } s.mo = null; }
  }
  function close(s, atAbs, timedOut) {
    if (s.end != null) return;
    // Listeners can finish their display in this task while the profiler records its quiet tail separately.
    s.finishing = offset(s, finite(atAbs) ? atAbs : now());
    try {
      if (root.document && typeof root.CustomEvent === "function")
        root.document.dispatchEvent(new root.CustomEvent("kscope:dispatch-finishing", {detail: {id: s.id}}));
    } catch (_) { /* advisory */ }
    s.end = round(Math.max(0, (finite(atAbs) ? atAbs : now()) - s.start));
    s.timed_out = !!timedOut;
    teardown(s);
    s.result = compute(s, s.end);
    if (s.painted_ms != null || s.primaryDone) {
      const doneName = s.verb === "build" ? "panes" : "settled";
      if (!s.marks.some(m => m.name === doneName)) s.marks.push({name: doneName, at_ms: s.end, done: true});
      s.result = compute(s, s.end);
    }
    lastProfile = s.result.profile;     // the final result's, which a later unmark edits in place
    kept.push(s);
    while (kept.length > KEEP) kept.shift();
    if (active === s) active = null;
    paintClocks(s);
    const waiters = s.waiters; s.waiters = [];
    for (const w of waiters) { try { w(s.result); } catch (_) { /* a listener threw */ } }
    try {
      if (root.document && typeof root.CustomEvent === "function")
        root.document.dispatchEvent(new root.CustomEvent("kscope:dispatch-settled",
          { detail: { id: s.id, verb: s.verb, result: s.result } }));
    } catch (_) { /* advisory */ }
  }
  function supersede(s) {
    if (!s || s.end != null) return;
    s.superseded = true;
    close(s, now(), false);
  }
  // Ends now, in words, so the next build cannot join it and inherit another press's click.
  function abandon(s, why) {
    if (!s || s.end != null) return;
    s.abandoned = true;
    add(s, "marks", {name: "abandoned: " + String(why || "refused"), at_ms: offset(s, now())});
    close(s, now(), false);
  }
  // A handed-off dispatch (build first, then run) is closed by whoever paints its result.
  function paintedId(id) {
    const s = byId(id);
    if (s && s.end == null) painted(s);
  }
  function readyId(id) {
    const s = byId(id);
    if (!s || s.end != null) return;
    if (!s.primaryDone) { s.primaryDone = true; s.primaryAt = now(); }
    touch(s);
  }
  function byId(id) {
    if (active && active.id === id) return active;
    for (let i = kept.length - 1; i >= 0; i--) if (kept[i].id === id) return kept[i];
    return null;
  }

  // join (an armed fire after a build, a build-first before a run) marks the hand-over instead of starting a second clock.
  function dispatch(opts) {
    opts = opts || {};
    const verb = String(opts.verb || "");
    if (opts.join && active && active.end == null) {
      mark(verb + " after " + (active.verb || "dispatch"));
      active.primaryDone = false; active.primaryAt = null;
      if (verb) active.verb = verb;
      // The joined verb's request is the primary leg now; the build before it is the gate.
      for (const r of active.requests) delete r.primary;
      active.primary = null;
      return handle(active);
    }
    if (active) supersede(active);
    active = newSession(opts.at, verb, "launch", opts.trigger || "button");
    return handle(active);
  }
  function handle(s) {
    return {
      id: s.id,
      startedAt: s.start,
      mark: (name, o) => mark(name, o, s),
      painted: () => painted(s),
      abandon: (why) => abandon(s, why),
      settled: new Promise(resolve => {
        if (s.end != null) resolve(s.result); else s.waiters.push(resolve);
      }),
      clockHtml: (kind) => clockHtml(s.id, kind),
      elapsed: () => s.end != null ? s.end : offset(s, now()),
    };
  }
  // Inside an unpainted launch dispatch it is that dispatch's build leg; alone, it opens a source-owned one.
  function start(at, opts) {
    if (active && active.end == null && active.owner === "launch" && !active.primaryDone) {
      const stale = !active.requests.length && (now() - active.start) >= JOIN_STALE_MS;
      if (!stale) { mark("build dispatch"); return active; }
      abandon(active, "no request left this dispatch; a later build did not join it");
    }
    if (active) supersede(active);
    active = newSession(at, "build", "source", (opts && opts.trigger) || "source");
    return active;
  }
  function begin(name, id) {
    const s = id == null ? active : byId(id);
    if (!s || s.end != null) return () => {};
    const row = {name, at_ms: offset(s, now()), ms: null};
    add(s, "spans", row);
    touch(s);
    return () => {
      if (row.ms == null) row.ms = round(Math.max(0, offset(s, now()) - row.at_ms));
      touch(s);
    };
  }
  function mark(name, opts, s) {
    s = typeof s === "number" ? byId(s) : s || active;
    if (!s || s.end != null || !name) return;
    const at = offset(s, now());
    const have = s.marks.find(m => m.name === name);
    if (have) { if (opts && opts.replace) have.at_ms = at; }
    else add(s, "marks", {name: String(name), at_ms: at});
    touch(s);
    paintClocks(s);
  }
  // A milestone that turned out false (a verdict pushed ahead of a save that then failed) leaves the clock.
  // A settled clock keeps its milestones unless the caller withdraws one ({closed: true}): a verdict whose
  // save failed after a later build closed the clock was still never a milestone.
  function unmark(name, id, opts) {
    const s = id == null ? active : byId(id);
    if (!s || !name || (s.end != null && !(opts && opts.closed))) return;
    const i = s.marks.findIndex(m => m.name === name);
    if (i < 0) return;
    s.marks.splice(i, 1);
    // A closed clock's frozen result keeps every other number (a recompute would take in rows a late
    // reply changed); only the mark leaves it, in place, so each holder of that result (last(), a
    // settled listener) loses it too, and the bars drawn from it redraw.
    if (s.end != null && s.result && s.result.profile && Array.isArray(s.result.profile.marks)) {
      const pm = s.result.profile.marks, j = pm.findIndex(m => m.name === name);
      if (j >= 0) pm.splice(j, 1);
      try {
        if (root.document && typeof root.CustomEvent === "function")
          root.document.dispatchEvent(new root.CustomEvent("kscope:dispatch-unmarked", { detail: { id: s.id, name } }));
      } catch (_) { /* advisory */ }
    }
    paintClocks(s);
  }
  // The mode's result pane has drawn. From here the dispatch waits for the
  // follow-up legs to go quiet.
  function painted(s) {
    s = s || active;
    if (!s || s.end != null) return;
    const t = now();
    if (!s.primaryDone) { s.primaryDone = true; s.primaryAt = t; }
    if (s.painted_ms == null) {
      s.painted_ms = offset(s, t);
      if (!s.marks.some(m => m.name === "painted")) add(s, "marks", {name: "painted", at_ms: s.painted_ms});
    }
    touch(s, t);
    paintClocks(s);
  }

  // ------------------------------------------------------------ requests
  function headers(res) {
    const result = {};
    if (!res.headers || typeof res.headers.get !== "function") return result;
    for (const [name, key] of Object.entries({
      gateway_connect_ms: "X-Gw-Connect-Ms", gateway_exchange_ms: "X-Gw-Upstream-Ms",
      gateway_headers_ms: "X-Gw-Headers-Ms", gateway_body_ms: "X-Gw-Body-Ms",
      gateway_prepare_ms: "X-Gw-Prepare-Ms", gateway_gzip_ms: "X-Gw-Gzip-Ms",
      encoded_bytes: "Content-Length", decoded_bytes: "X-JSON-Bytes"
    })) {
      const raw = res.headers.get(key);
      if (raw != null && raw !== "" && Number.isFinite(Number(raw))) result[name] = Number(raw);
    }
    const timing = res.headers.get("Server-Timing") || "";
    for (const item of timing.split(",")) {
      const m = item.trim().match(/^(ks_[a-z_]+);dur=([0-9.]+)$/);
      if (m && Number.isFinite(Number(m[2]))) result[m[1] + "_ms"] = Number(m[2]);
    }
    return result;
  }
  function payloadTiming(s, row, value) {
    if (value?.timings && typeof value.timings === "object") row.stages = value.timings;
    const build = {};
    for (const key of ["elapsed_ms", "phase_a_elapsed_ms", "upgrade_wait_ms", "server_ms"])
      if (finite(value?.[key])) build[key] = value[key];
    for (const [key, ms] of Object.entries(value?.phase_a_stages || {}))
      if (finite(ms)) build["phase_a." + key] = ms;
    if (Object.keys(build).length) row.build = build;
    // L1's payload.server_ms, else the worker total plus the parent's host blocks.
    const t = row.stages;
    if (finite(value?.server_ms)) row.server_ms = value.server_ms;
    else if (t && typeof t === "object") {
      const host = (t.host && typeof t.host === "object") ? t.host : null;
      const a = finite(t.total_ms) ? t.total_ms : 0;
      const b = host && finite(host.total_ms) ? host.total_ms : 0;
      // inferred, not measured: a stopped op's checkpoint total stops short of the server's own time
      if (a || b) { row.server_ms = round(a + b); row.server_ms_inferred = true; }
    }
    // A ktime reply's elapsed_ms is the whole op, so its gpu leg is run_ms.
    const gpu = /\/api\/ktime$/.test(row.name) ? value?.run_ms : value?.elapsed_ms;
    if (finite(gpu)) { row.gpu_ms = gpu; row.gpu_label = legLabel(row); }
    if (finite(value?.elapsed_ms)) row.elapsed_ms = value.elapsed_ms;
    // Follow-up requests can finish after the build face paints. Update only their own live clock.
    if (s.end == null) paintClocks(s);
    for (const [re, nameOf] of LEG) {
      if (re.test(row.name)) { const nm = nameOf(value); if (nm && nm !== "reply") mark(nm, null, s); break; }
    }
  }
  // The boundary round trip for run/profile, the op's own time for build or trace: no chip calls a compile a GPU round trip.
  function legLabel(row) {
    const n = row && row.name || "";
    if (/\/api\/(sassrun|project_run|profile|ktime)$/.test(n)) return "gpu leg";
    if (/\/api\/(recompile|project_build|rebuild)$/.test(n)) return "build op";
    if (/\/api\/(trace|project_trace)$/.test(n)) return "trace op";
    return "op";
  }
  function isPrimary(s, row) {
    if (row.method !== "POST") return false;
    const re = PRIMARY[s.verb];
    if (re) return re.test(row.name);
    return !/\/api\/(plan|plan_eval|plan_generate|status)$/.test(row.name);
  }
  let requestSequence = 0;
  const nextReqId = () => "ui_" + Date.now().toString(36) + "_" + (requestSequence + 1);
  // The bytes the req_id stamp below adds to the next body, `,"req_id":"<id>"`, so a body checked against the serve's
  // limit is counted as it goes on the wire (PanesBase.overCap)
  const reqIdBytes = () => ',"req_id":""'.length + nextReqId().length;
  // Every op POST carries the page's own req_id, a transport key the serve pops before the op (docs/CONCURRENCY.md),
  // and so does /api/cancel (test_launchpane_ui). The serve's other main-process endpoints (serve/handler.py do_POST)
  // are not ops: nothing admits them, so an id would name no lanes.pending row, and they get none.
  const NOT_OPS = new Set(["draft_save", "draft_drop", "settings", "page_settings", "watch"]);
  async function profiledFetch(url, opts) {
    // An independent action can keep its own progress without joining the active capture.
    // It still uses the normal request-id and cancellation transport below.
    const profile = opts?.kscopeProfile !== false;
    if (opts && Object.prototype.hasOwnProperty.call(opts, "kscopeProfile")) {
      opts = {...opts};
      delete opts.kscopeProfile;
    }
    const op = pathOf(url).match(/\/api\/([a-z_]+)(?:[?#]|$)/)?.[1];
    let request = null;
    // (`op` is undefined for a name the pattern misses, h5_list: stamped)
    if (!NOT_OPS.has(op) && opts?.method === "POST" && typeof opts.body === "string") {
      try {
        request = JSON.parse(opts.body);
        if (request && typeof request === "object" && !Array.isArray(request)) {
          // the id is added to the body's own text, so every other byte goes as the caller wrote it (a decimal
          // such as 2.0 in a sweep edit stays 2.0, which a parse and stringify would turn into 2)
          if (request.req_id === undefined) {
            request.req_id = nextReqId(); requestSequence++;
            const text = opts.body.trimEnd(), empty = Object.keys(request).length === 1;
            opts = {...opts, body: text.slice(0, -1) + (empty ? "" : ",") + '"req_id":' + JSON.stringify(request.req_id) +
              "}"};
          }
        } else request = null;
      } catch (_) { /* transport preserves a non-JSON body */ }
    }
    const s = profile ? active : null;
    // A cancel carries its press's cancel_id to name what it stops; it is
    // not one of the press's requests. Reported as one, it replaced the op
    // the busy line follows, and the line's progress went blank while the
    // cancel was out. It keeps its own req_id.
    const facts = request && op !== "cancel" && {op, req_id: request.req_id, name: request.name || null};
    if (op && facts && request.cancel_id) root.LaunchPanel?.requestSent?.(request.cancel_id, facts);
    if (!s || s.end != null || prefetch(opts)) return root.fetch(url, opts);
    const row = {name: pathOf(url), method: opts?.method || "GET",
                 at_ms: offset(s, now()), end_ms: null};
    if (opts?.ks_role) row.role = opts.ks_role;     // what the caller asked it for (app.js: the panes' rows)
    add(s, "requests", row);
    if (!s.primary && isPrimary(s, row)) {
      s.primary = row; row.primary = true;
      if (op && facts) root.LaunchPanel?.requestSent?.(request.cancel_id, facts, true);
    }
    if (!POLL.test(row.name)) touch(s);
    let res;
    try {
      res = await root.fetch(url, opts);
      row.headers_at_ms = offset(s, now());
      // A caller that discards the body must not look like a stalled request.
      row.end_ms = row.headers_at_ms;
      row.body_unmeasured = true;
      row.wait_headers_ms = round(row.headers_at_ms - row.at_ms);
      row.status = res.status;
      row.response = headers(res);
      if (!POLL.test(row.name)) touch(s);
    } catch (error) {
      row.end_ms = offset(s, now()); row.error = "request failed";
      if (!POLL.test(row.name)) touch(s);
      throw error;
    }
    // Keep the native Response; reading text first separates the body wait from JSON.parse CPU.
    const readText = typeof res.text === "function" ? res.text.bind(res) : null;
    const readJSON = (!readText && typeof res.json === "function") ? res.json.bind(res) : null;
    ROWS.set(res, {s, row});
    // A body read is a wait the person sees: keep the row open so the dispatch cannot settle under a download.
    for (const kind of ["arrayBuffer", "blob", "text"]) {
      const orig = typeof res[kind] === "function" ? res[kind].bind(res) : null;
      if (!orig) continue;
      res[kind] = async () => {
        row.end_ms = null;
        delete row.body_unmeasured;
        try { return await orig(); }
        finally {
          row.body_end_ms = row.end_ms = offset(s, now());
          if (!POLL.test(row.name)) touch(s);
        }
      };
    }
    if (readText || readJSON) res.json = async () => {
      const tBody = now();
      row.end_ms = null;
      delete row.body_unmeasured;
      try {
        // Adapters may expose only json(): report the combined interval.
        if (!readText) {
          const value = await readJSON();
          row.body_json_ms = round(now() - tBody);
          payloadTiming(s, row, value);
          takeReply(res, value);
          return value;
        }
        const text = await readText();
        row.body_end_ms = offset(s, now());
        row.body_decode_ms = round(now() - tBody);
        const tParse = now();
        let value;
        try { value = JSON.parse(text); }
        finally { row.json_parse_ms = round(now() - tParse); }
        payloadTiming(s, row, value);
        takeReply(res, value);
        return value;
      } catch (error) {
        row.error = "body read or JSON parse failed";
        throw error;
      } finally {
        row.end_ms = offset(s, now());
        if (!POLL.test(row.name)) touch(s);
      }
    };
    return res;
  }
  // For a caller that reads the body its own way (a streamed ktime reply) and reports the decoded value.
  const ROWS = new WeakMap();
  function bodyDone(res, value) {
    const hit = ROWS.get(res);
    if (!hit) return;
    const {s, row} = hit;
    if (s.end != null) return;
    row.body_end_ms = row.end_ms = offset(s, now());
    delete row.body_unmeasured;
    if (value && typeof value === "object") { payloadTiming(s, row, value); takeReply(res, value); }
    if (!POLL.test(row.name)) touch(s);
  }
  // A press that answered pending (sassedit.js postPress) gets its reply from a later api/run_result read, and
  // replyOf(first, last) says so. That reply is the press's: once it is read, the press's own row ends when it
  // arrived and takes its server and GPU figures, so the wait between counts as the server's, as for a direct reply.
  const REPLY_OF = new WeakMap();
  function replyOf(first, last) {
    const hit = ROWS.get(first);
    if (hit && last && typeof last === "object") REPLY_OF.set(last, hit);
  }
  function takeReply(res, value) {
    const first = REPLY_OF.get(res), read = ROWS.get(res);
    if (!first || !read || first.s.end != null || !value || typeof value !== "object") return;
    const p = first.row;
    p.headers_at_ms = read.row.headers_at_ms;
    p.status = read.row.status;
    p.response = read.row.response;
    p.body_end_ms = p.end_ms = offset(first.s, now());
    delete p.body_unmeasured;
    payloadTiming(first.s, p, value);
  }
  function union(intervals, total) {
    const sorted = intervals.map(([a, b]) => [Math.max(0, a), Math.min(total, b)])
      .filter(([a, b]) => finite(a) && finite(b) && b > a).sort((a, b) => a[0] - b[0]);
    let sum = 0, end = 0;
    for (const [a, b] of sorted) { sum += Math.max(0, b - Math.max(a, end)); end = Math.max(end, b); }
    return sum;
  }

  // Clipped to `end`: the settle time, or the moment of a snapshot.
  function compute(s, end) {
    const requests = s.requests.filter(r => r.at_ms <= end).map(r => ({...r,
      pending: r.end_ms == null || r.end_ms > end,
      ms: round(Math.max(0, Math.min(end, r.end_ms ?? end) - r.at_ms))}));
    const spans = s.spans.filter(r => r.at_ms <= end).map(r => ({...r,
      pending: r.ms == null || r.at_ms + r.ms > end,
      ms: round(Math.max(0, Math.min(end - r.at_ms, r.ms ?? end)))}));
    const reqIntervals = requests.map(r => [r.at_ms, r.at_ms + r.ms]);
    const spanIntervals = spans.map(r => [r.at_ms, r.at_ms + r.ms]);
    const requestMs = union(reqIntervals, end), renderMs = union(spanIntervals, end);
    const covered = union([...reqIntervals, ...spanIntervals], end);
    const prim = s.primary ? requests.find(r => r.primary) || null : null;
    const primary = prim ? {
      name: prim.name, at_ms: prim.at_ms, headers_at_ms: prim.headers_at_ms ?? null,
      body_end_ms: prim.body_end_ms ?? null, end_ms: prim.end_ms ?? null,
      server_ms: prim.server_ms ?? null, gpu_ms: prim.gpu_ms ?? null,
      elapsed_ms: prim.elapsed_ms ?? null, gpu_label: prim.gpu_label || legLabel(prim),
      stages: prim.stages || null, status: prim.status ?? null } : null;
    const profile = {schema: "kernelscope/build-profile@2", id: s.id, total_ms: end,
      verb: s.verb, owner: s.owner, timed_out: s.timed_out, superseded: s.superseded,
      settled: s.end != null,
      // Every at_ms is relative to the trigger's instant.
      start_epoch_ms: s.start_epoch_ms, trigger: s.trigger,
      ui_changes: s.ui.filter(u => u.at_ms <= end).map(u => ({...u})),
      marks: s.marks.map(m => ({...m})), painted_ms: s.painted_ms, primary,
      requests, spans, resources: s.resources.map(r => ({...r})),
      long_tasks: s.long_tasks.map(r => ({...r})), truncated: s.truncated,
      coverage: {requests_ms: round(requestMs), render_ms: round(renderMs),
        overlap_ms: round(requestMs + renderMs - covered),
        unclassified_ms: round(Math.max(0, end - covered))}};
    // Late responses after a new dispatch starts must never rewrite either's evidence.
    const frozen = JSON.parse(JSON.stringify(profile));
    return {total_ms: end, e2e_ms: end, profile: frozen, rows: [
      {name: "request wait / processing", ms: round(requestMs), what: "Union of instrumented request intervals, including body read and JSON parse."},
      {name: "render / picker", ms: round(renderMs), what: "Union of measured browser render intervals; may overlap requests."},
      {name: "overlap (subtract)", ms: round(requestMs + renderMs - covered), what: "Time counted in both rows above; counted once in total."},
      {name: "unclassified browser time", ms: round(Math.max(0, end - covered)), what: "Gaps outside those intervals. Not an estimate of network time."}
    ]};
  }
  // Inside a launch dispatch a snapshot (the clock runs on); in a source-owned one it also marks the build painted.
  function finish(totalMs, id) {
    const s = id == null ? active : byId(id);
    if (!s) return null;
    if (s.end != null) return s.result;
    if (s.owner === "source" && !s.primaryDone) painted(s);
    const end = finite(totalMs) ? totalMs : offset(s, now());
    const snap = compute(s, end);
    lastProfile = snap.profile;
    snap.e2e = e2eOf(s.id);
    return snap;
  }
  // The dispatch as a whole, for the stage bar and the chips: total, marks,
  // the primary leg's boundaries and the server's own figures for it.
  function e2eOf(id) {
    const s = id == null ? (active || kept[kept.length - 1]) : byId(id);
    if (!s) return null;
    const end = s.end != null ? s.end : offset(s, now());
    const r = s.result || compute(s, end);
    const p = r.profile;
    return {id: s.id, verb: s.verb, owner: s.owner, e2e_ms: end, settled: s.end != null || s.finishing != null,
            timed_out: s.timed_out, superseded: s.superseded,
            start_epoch_ms: p.start_epoch_ms, trigger: p.trigger, ui_changes: p.ui_changes,
            marks: p.marks, painted_ms: p.painted_ms, primary: p.primary,
            requests: p.requests, spans: p.spans, coverage: p.coverage,
            long_tasks: p.long_tasks};
  }

  // The Build's own requests: its compile, its inline-SASS proof and its run. The panes' follow-up reads
  // each wait for their own lane, and summed with the Build's they showed a fresh person 1.2 s "queued" on a
  // Build whose own requests waited a few ms.
  const OWN = /(?:^|\/)api\/(recompile|recompile_upgrade|inline_sass|sassrun|run|project_run)(?:[?#]|$)/;
  // Resource Timing rows describe the same requests and are not counted twice. ``followUps`` sums the
  // other requests' waits instead.
  function queueMs(id, followUps = false) {
    const s = id == null ? active : byId(id);
    // A late reply cannot revise the evidence frozen when this clock settled or was superseded.
    const requests = s?.result?.profile.requests || s?.requests || [];
    return Math.round(requests.reduce((sum, row) => {
      const ms = row.stages?.host?.queue_ms;
      return sum + (finite(ms) && ms > 0 && OWN.test(row.name || "") !== followUps ? ms : 0);
    }, 0));
  }

  // One renderer for the number a person reads: total ("1.9 s") or milestones; data-e2e-clock lets paintClocks update
  // in place without counting as activity.
  const SHOW = {compiled: 1, verified: 1, built: 1, patched: 1, panes: 1, settled: 1};
  function evidence(s) {
    const p = s.primary;
    const bits = [];
    if (p && finite(p.server_ms)) bits.push("server " + fmtClock(p.server_ms));
    if (p && finite(p.gpu_ms)) bits.push((p.gpu_label || legLabel(p)) + " " + fmtClock(p.gpu_ms));
    return bits;
  }
  function titleOf(s) {
    const end = s.end != null ? s.end : offset(s, now());
    const lines = ["from click to " + (s.end != null ? "settled" : "now") + ": " + fmtClock(end) +
      (s.end != null ? "" : " (still settling)") +
      (s.timed_out ? " — closed at the cap, follow-ups never went quiet" : "") +
      (s.superseded ? " — superseded by a newer dispatch" : ""),
      "trigger" + (s.trigger ? " (" + s.trigger + ")" : "") + " at " + fmtWall(s.start_epoch_ms) +
      (s.end != null ? " · settled at " + fmtWall(s.start_epoch_ms + end) : "")];
    const ms = s.marks.slice().sort((a, b) => a.at_ms - b.at_ms);
    if (ms.length) lines.push("milestones: " + ms.map(m => m.name + " " + fmtClock(m.at_ms)).join(" · "));
    const p = s.primary;
    if (p) {
      const seg = [];
      seg.push("request left " + fmtClock(p.at_ms));
      if (finite(p.headers_at_ms)) seg.push("first byte " + fmtClock(p.headers_at_ms));
      if (finite(p.body_end_ms)) seg.push("body " + fmtClock(p.body_end_ms));
      if (finite(p.end_ms)) seg.push("parsed " + fmtClock(p.end_ms));
      lines.push(p.name.replace(/^\/api\//, "") + ": " + seg.join(" · "));
      const ev = evidence(s);
      if (ev.length) lines.push("server: " + ev.join(" · ") +
        " (the rest is the wire, the browser and the follow-ups)");
    }
    return lines.join("\n");
  }
  function innerOf(s, kind, pending = true) {
    if (kind === "queue") {
      const ms = queueMs(s.id), more = queueMs(s.id, true);
      return ms >= 500 ? ' &middot; <span class="ed-clientms" title="Queued ' + ms +
        ' ms waiting for a server lane (the compile, the proof and the run)' +
        (more > 0 ? '; the panes\' follow-up reads waited ' + more + ' ms more for theirs' : '') + '.">' +
        (ms / 1000).toFixed(1) + " s queued</span>" : "";
    }
    const done = s.end != null || s.finishing != null;
    const end = s.end ?? s.finishing ?? s.painted_ms ?? offset(s, now());
    if (!done && kind !== "milestones") return pending
      ? '<b class="bp-pending" aria-hidden="true">&nbsp;</b>'
      : '';
    if (kind === "milestones") {
      const ms = s.marks.filter(m => SHOW[m.name]).sort((a, b) => a.at_ms - b.at_ms);
      const parts = ms.map(m => esc(m.name) + " <b" + (m.done ? ' data-e2e-num="1"' : "") + ">" +
        esc(fmtClock(m.at_ms)) + "</b>");
      if (!done) parts.push(/* not a wait: an abbreviated value or static text. */ "…");
      else if (!ms.some(m => m.done)) parts.push("settled <b data-e2e-num=\"1\">" + esc(fmtClock(end)) + "</b>");
      return parts.join(" · ");
    }
    return '<b data-e2e-num="1">' + esc(fmtClock(end)) + "</b>";
  }
  function clockHtml(id, kind, options) {
    const s = id == null ? active : byId(id);
    if (!s || s.abandoned) return "";
    kind = kind === "milestones" || kind === "queue" ? kind : "total";
    const pending = options?.pending !== false;
    return '<span class="bp-clock" data-e2e-clock="' + s.id + '" data-e2e-kind="' + kind +
      '"' + (pending ? '' : ' data-e2e-pending="false"') +
      ' title="' + esc(titleOf(s)) + '">' + innerOf(s, kind, pending) + "</span>";
  }
  // In place: replacing the element would be a DOM change the clock counts as activity.
  function paintClocks(s) {
    const doc = root.document;
    if (!doc || !doc.querySelectorAll) return;
    let els;
    try { els = doc.querySelectorAll('[data-e2e-clock="' + s.id + '"]'); } catch (_) { return; }
    const title = titleOf(s);
    els.forEach(el => {
      const kind = el.getAttribute("data-e2e-kind");
      const html = innerOf(s, kind, el.getAttribute("data-e2e-pending") !== "false");
      if (el.innerHTML !== html) el.innerHTML = html;
      if (el.getAttribute("title") !== title) el.setAttribute("title", title);
    });
  }

  // An id aged out of the ring is null: another dispatch's timing is never substituted.
  function profileOf(id) {
    if (id == null) return lastProfile;
    const s = byId(id);
    if (s && s.result) return s.result.profile;
    // Still open: a snapshot of this dispatch, never whichever closed last.
    if (s) return compute(s, offset(s, now())).profile;
    return null;
  }
  // No longer kept: the button says so instead of saving another fold's.
  function download(id, btn) {
    const p = profileOf(id);
    if (!p) {
      if (btn) {
        btn.disabled = true;
        btn.textContent = "timing no longer kept";
        btn.title = "only the last " + KEEP + " dispatches keep their timing; " +
          "this fold's has been dropped";
      }
      return false;
    }
    if (!root.document) return false;
    const url = URL.createObjectURL(new Blob([JSON.stringify(p, null, 2)], {type: "application/json"}));
    const a = root.document.createElement("a"); a.href = url;
    a.download = "kernelscope-" + (p.verb || "build") + "-timing.json";
    a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  // the node harness shortens the windows; the page never calls this
  function configure(o) {
    o = o || {};
    if (finite(o.quiet_ms) && o.quiet_ms > 0) QUIET_MS = o.quiet_ms;
    if (finite(o.cap_ms) && o.cap_ms > 0) SETTLE_CAP_MS = o.cap_ms;
    if (finite(o.hard_cap_ms) && o.hard_cap_ms > 0) HARD_CAP_MS = o.hard_cap_ms;
    if (finite(o.join_stale_ms) && o.join_stale_ms > 0) JOIN_STALE_MS = o.join_stale_ms;
    return {quiet_ms: QUIET_MS, cap_ms: SETTLE_CAP_MS, hard_cap_ms: HARD_CAP_MS,
            join_stale_ms: JOIN_STALE_MS};
  }
  return {start, begin, fetch: profiledFetch, reqIdBytes, finish, queueMs, union, download, profileOf, configure, replyOf,
          dispatch, mark, unmark, painted: () => painted(active), paintedId, readyId, bodyDone,
          abandon: (why) => abandon(active, why), legLabel,
          clockId: () => (active && active.end == null) ? active.id : null,
          current: () => (active && active.end == null) ? e2eOf(active.id) : null,
          e2e: e2eOf, clockHtml, fmtClock, fmtWall, epochOf,
          // a settled dispatch's result, by id or the newest
          result: (id) => { const s = id == null ? kept[kept.length - 1] : byId(id); return s && s.result ? s.result : null; },
          last: () => lastProfile && JSON.parse(JSON.stringify(lastProfile)),
          get QUIET_MS() { return QUIET_MS; }, get SETTLE_CAP_MS() { return SETTLE_CAP_MS; }};
});
