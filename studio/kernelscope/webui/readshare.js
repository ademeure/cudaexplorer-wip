"use strict";
// One request for identical reads in flight. A page open sent `runs` 8 times, `undo_list` 4, `exp_tree` 3 and
// `bench_ledger` 3, because several modules answer the same event with the same request, and each waited for one of
// the browser's six connections behind the slow reads. A read in SHARED joins an identical request (the same op and
// body, less the per-request ids) that is still waiting for its answer, until a request that may change what it
// reads: any POST that is not a known read ends the shares when it is sent, since the serve answers an artifact's
// requests in order, and again when it lands; a build, file or import watch ends them when its news lands. A landed
// answer is not reused, because another tab or an agent may have changed it since, except in a step's fresh window:
// from the landing of a step's reply (it saved a state, and every pane reads that state again in waves, a moment
// apart) until the next write, a watch's or module's news, the step's dispatch settling or FRESH_MS, an answer
// that landed in it serves the identical reads after it. Each caller gets its own copy of the response as it streams
// in.
// index.html loads it before every module that fetches; app_load.js's look-mode net wraps it.
(function () {
  // reads whose identical requests share one answer
  // (never a large body: a timeline or trace read twice is its callers' to fix, and a clone nobody reads would hold
  // the whole download)
  const SHARED = new Set(["runs", "exp_tree", "undo_list", "bench_ledger", "ref_set", "launch_spec", "plan",
    "profile_source"]);
  // ops that only read, so their replies leave the shares standing; every other POST ends them
  // (not project_load or project_entries: either may migrate an old build record)
  const READS = new Set([...SHARED, "ktime_get", "sass_trace_get", "projects", "sass_pipe", "sass_pipes",
    "artifact_slice", "compileiq_servers", "comparison_get", "profile_get", "power_get", "defines_list", "state",
    "patch_history", "sass_textedit", "plan_header", "latency_recompute", "readback_preview", "sass_pane",
    "library_source", "library_symbol"]);
  // GET answers that announce a change: a build's view or verdict, a file on disk, an agent's import
  const CHANGE_GETS = new Set(["build_watch", "watch", "import_events"]);
  // GET reads that share as the POST reads do, keyed by their query. Not `patches`: a refresh of the patch state reads
  // the serve's now (panes_base.js fetchPatches coalesces its own burst), so a kept answer would hide a new patch.
  // `lanes` serves the op-time probes too (outputpane.js busyProbeRead, livestatus.js probeWait), which may take an
  // answer up to FRESH_HIT_MS old: they ask again a second or two later.
  const GET_SHARED = new Set(["drafts", "lanes", "ktime_marks"]);
  // writes whose landed reply opens a fresh window
  const FRESH_AFTER = new Set(["recompile", "recompile_upgrade", "project_build", "project_build_upgrade",
    "inline_sass", "sass_textedit", "patch_history", "checkout"]);
  const FRESH_MS = 5000;
  // how long a kept answer serves: about as old as a slow read's shared answer can be, so another tab's
  // write a moment later is not hidden for the rest of the window
  const FRESH_HIT_MS = 1500;

  // ops that read or write by their body: lookWrites (app_load.js) names the writing forms (a plan with a source, a
  // SASS edit that is not a dump or dry run, a ref_set that sets something)
  const BY_BODY = new Set(["plan", "plan_header", "ref_set", "launch_spec", "sass_textedit", "patch_history"]);

  // The op of a request to /api/<op>, its method, and its JSON body less the per-request ids (null when absent or
  // not a JSON object).
  function requestOf(input, init) {
    // a Request object is never shared; one that is not a GET counts as a write
    if (typeof Request !== "undefined" && input instanceof Request)
      return { op: "?", method: String((init && init.method) || input.method || "GET").toUpperCase(), body: null,
               request: true };
    if (typeof input !== "string" && !(typeof URL !== "undefined" && input instanceof URL)) return null;
    const m = /(?:^|\/)api\/([a-z_0-9]+)(?:[?#]|$)/.exec(String(input));
    if (!m) return null;
    const method = String((init && init.method) || "GET").toUpperCase();
    if (method === "GET" || method === "HEAD") {
      // the query in a stable order, so two modules' reads match whatever order they built it in
      const q = String(input).split("#")[0].split("?").slice(1).join("?");
      return { op: m[1], method, body: null, query: q.split("&").filter(Boolean).sort().join("&") };
    }
    let body = null;
    // Only a body that decides the answer is parsed: a SASS edit's is megabytes, and one that does not name itself a
    // dump or a dry run is a write whatever else it holds.
    const text = init && typeof init.body === "string" ? init.body : null;
    const needed = SHARED.has(m[1]) || (BY_BODY.has(m[1]) &&
      (m[1] !== "sass_textedit" || /"(dump_only|dry_run)":\s*true/.test(text || "")));
    if (method === "POST" && text !== null && needed) {
      try { body = JSON.parse(init.body); } catch (e) { body = null; }
      if (body && typeof body === "object" && !Array.isArray(body)) {
        body = Object.assign({}, body);
        delete body.req_id;        // buildprofile.js stamps every POST
      } else body = null;
    }
    return { op: m[1], method, body };
  }
  // Before app_load.js has loaded, every request of a BY_BODY op counts as a write. exp_tree's select checks a node
  // out, and plan's copy_from saves the copied plan.
  function writes(op, body) {
    if (!READS.has(op)) return true;
    if (op === "exp_tree") return !body || body.select != null;
    if (op === "runs" && body && body.run_id != null) return true;    // settles and stores a held phase-A run
    if (op === "plan" && body && body.copy_from != null) return true;
    if (!BY_BODY.has(op)) return false;
    return typeof lookWrites === "function" ? !!lookWrites(op, body || {}, null) : true;
  }
  // Only a request with no headers past its content type shares: a prefetch or a look pass is its own request.
  function plainHeaders(h) {
    if (!h) return true;
    const names = typeof h.keys === "function" ? Array.from(h.keys()) : Object.keys(h);
    return names.every((k) => String(k).toLowerCase() === "content-type");
  }
  // A stable text of a JSON value: object keys sorted, so two modules' bodies match whatever order they built.
  function canon(v) {
    if (Array.isArray(v)) return "[" + v.map(canon).join(",") + "]";
    if (v && typeof v === "object")
      return "{" + Object.keys(v).sort().map((k) => JSON.stringify(k) + ":" + canon(v[k])).join(",") + "}";
    return JSON.stringify(v);
  }
  // The share key of a request, or null when it must go on its own.
  function shareKey(input, init) {
    const r = requestOf(input, init);
    if (r && r.method === "GET" && GET_SHARED.has(r.op))
      return plainHeaders(init && init.headers) ? "GET " + r.op + "?" + r.query : null;
    // a press's own read (its cancel_id) is cancelled with it, so it goes alone
    if (!r || r.method !== "POST" || !SHARED.has(r.op) || !r.body || r.body.cancel_id != null) return null;
    if (writes(r.op, r.body) || !plainHeaders(init && init.headers)) return null;
    return r.op + " " + canon(r.body);
  }
  // Does this request's answer end the shares? A POST that may write, or a GET that announces a change.
  function ends(input, init) {
    const r = requestOf(input, init);
    if (!r) return false;
    if (r.method === "GET" || r.method === "HEAD") return CHANGE_GETS.has(r.op);
    return r.request || writes(r.op, r.body);
  }

  // what a plain fetch rejects with: the signal's reason, else an AbortError
  function abortError(signal) {
    const r = signal && signal.reason;
    if (r !== undefined && r !== null) return r;
    return typeof DOMException === "function" ? new DOMException("The operation was aborted.", "AbortError")
      : Object.assign(new Error("The operation was aborted."), { name: "AbortError" });
  }
  // A caller's own copy of a shared response: its body streams in as the response's does, and the caller's signal
  // ends this copy alone (its read fails with the AbortError a plain fetch gives).
  function own(res, signal) {
    if (!signal || !res.body) return res;
    const reader = res.body.getReader();
    let onAbort = null;
    const off = () => { if (onAbort) signal.removeEventListener("abort", onAbort); onAbort = null; };
    const body = new ReadableStream({
      start(c) {
        onAbort = () => { off(); const e = abortError(signal); c.error(e); reader.cancel(e).catch(() => {}); };
        signal.addEventListener("abort", onAbort, { once: true });
      },
      pull(c) {
        return reader.read().then(({ done, value }) => {
          if (!onAbort) return;              // aborted meanwhile
          if (done) { off(); c.close(); } else c.enqueue(value);
        }, (e) => { off(); c.error(e); });
      },
      cancel(why) { off(); return reader.cancel(why); },
    });
    return new Response(body, { status: res.status, statusText: res.statusText, headers: res.headers });
  }

  function install(root) {
    if (!root || typeof root.fetch !== "function" || root.KReadShare) return;
    const perfNow = () => (root.performance && root.performance.now ? root.performance.now() : Date.now());
    // one page's shares: the requests in flight, their counts, what ended them
    let gen = 0;
    const shares = new Map();          // key -> {p, waiters: [{signal, resolve, reject, onAbort}], ctl}
    const counts = { sent: 0, joined: 0, ended: 0, fresh: 0 };
    const endedBy = {};                // what ended the shares, by op or event: the harness reads it
    // the fresh window: {answers: key -> {p: Promise of {status, statusText, type, text}, at}, timer}, or null
    let fresh = null;
    function closeFresh() {
      if (fresh) clearTimeout(fresh.timer);
      fresh = null;
    }
    function openFresh() {
      closeFresh();
      fresh = { answers: new Map(), timer: setTimeout(closeFresh, FRESH_MS) };
      if (fresh.timer && fresh.timer.unref) fresh.timer.unref();     // node's harness exits without waiting
    }
    function stale(why) {
      gen++;
      counts.ended++;
      const k = typeof why === "string" ? why : (why && why.type) || "?";
      endedBy[k] = (endedBy[k] || 0) + 1;
      shares.clear();
      // a step's own news (its view, its verdict, its end, its project's announcement, the patch state it moved, its
      // dispatch settling) says nothing about the state its reply saved
      if (k !== "build_watch" && k !== "kscope:project-built" && k !== "sass-history-changed" &&
          k !== "kscope:dispatch-settled") closeFresh();
    }
    // A landed answer kept for the fresh window it was asked in, read once as text.
    function keep(w, key, res) {
      if (!w || fresh !== w || !res.ok) return;
      const p = res.clone().text().then((text) => ({ status: res.status, statusText: res.statusText,
        type: res.headers.get("content-type") || "application/json", text }));
      const e = { p, at: perfNow() };
      w.answers.set(key, e);
      p.catch(() => { if (w.answers.get(key) === e) w.answers.delete(key); });
    }
    // An identical read in the window: a Response of the kept answer (marked X-KS-Read: fresh), else null.
    function fromFresh(key, input, init) {
      const e = fresh && fresh.answers.get(key);
      if (!e) return null;
      if (perfNow() - e.at > FRESH_HIT_MS) { fresh.answers.delete(key); return null; }
      const p = e.p;
      const signal = init && init.signal;
      if (signal && signal.aborted) return Promise.reject(abortError(signal));
      counts.fresh++;
      const answer = p.then((a) => new Response(a.text, { status: a.status, statusText: a.statusText,
        headers: { "Content-Type": a.type, "X-KS-Read": "fresh" } }),
      () => share(key, input, init));
      return signal ? untilAborted(answer, signal) : answer;
    }
    // `p`, or the caller's abort once its signal fires: a kept answer whose body stalls ends this caller's wait, as
    // a plain fetch's abort would, and stays for the others
    function untilAborted(p, signal) {
      return new Promise((resolve, reject) => {
        const onAbort = () => reject(abortError(signal));
        signal.addEventListener("abort", onAbort, { once: true });
        p.then(resolve, reject).finally(() => signal.removeEventListener("abort", onAbort));
      });
    }
    // Wait for a share's answer. A caller's signal ends its own wait, and the request itself once no caller waits.
    function wait(key, s, signal) {
      if (signal && signal.aborted) return Promise.reject(abortError(signal));
      return new Promise((resolve, reject) => {
        const w = { signal, resolve, reject, onAbort: null };
        if (signal) {
          w.onAbort = () => {
            const i = s.waiters.indexOf(w);
            if (i < 0) return;
            s.waiters.splice(i, 1);
            reject(abortError(signal));
            if (!s.waiters.length) {
              if (shares.get(key) === s) shares.delete(key);
              if (s.ctl) s.ctl.abort();
            }
          };
          signal.addEventListener("abort", w.onAbort, { once: true });
        }
        s.waiters.push(w);
      });
    }
    const raw = root.fetch.bind(root);
    function share(key, input, init) {
      if (init && init.signal && init.signal.aborted) return Promise.reject(abortError(init.signal));
      let s = shares.get(key);
      if (s) {
        counts.joined++;
        return wait(key, s, init && init.signal);
      }
      const ctl = typeof AbortController === "function" ? new AbortController() : null;
      s = { p: null, waiters: [], ctl };
      const opts = Object.assign({}, init);
      if (ctl) opts.signal = ctl.signal; else delete opts.signal;
      counts.sent++;
      shares.set(key, s);
      const w = fresh;                 // the fresh window this read was asked in
      const p = wait(key, s, init && init.signal);
      // The share ends when the headers land: a later read is its own request, and every waiter takes its copy now,
      // before any of them reads the body. One waiter takes the response itself, so its signal aborts the request.
      raw(input, opts).then((res) => {
        if (shares.get(key) === s) shares.delete(key);
        keep(w, key, res);
        const ws = s.waiters.splice(0);
        for (const w of ws) if (w.onAbort) w.signal.removeEventListener("abort", w.onAbort);
        if (ws.length === 1) {
          const w = ws[0];
          if (w.signal && ctl) w.signal.addEventListener("abort", () => ctl.abort(w.signal.reason), { once: true });
          w.resolve(res);
          return;
        }
        const copies = ws.map((w, i) => (i === ws.length - 1 ? res : res.clone()));
        ws.forEach((w, i) => w.resolve(own(copies[i], w.signal)));
      }, (e) => {
        if (shares.get(key) === s) shares.delete(key);
        for (const w of s.waiters.splice(0)) {
          if (w.onAbort) w.signal.removeEventListener("abort", w.onAbort);
          w.reject(e);
        }
      });
      return p;
    }
    root.fetch = function (input, init) {
      let key = null;
      try { key = shareKey(input, init); } catch (e) { key = null; }
      if (key) return fromFresh(key, input, init) || share(key, input, init);
      let end = false;
      try { end = ends(input, init); } catch (e) { end = true; }
      const r = end ? requestOf(input, init) : null;
      const why = r ? r.op : "?";
      // A read sent after a write was answered after it, so it never joins one sent before; a watch's news is known
      // only when it lands.
      if (end && (!r || r.method === "POST")) stale(why);
      const out = raw(input, init);
      if (end) out.then((res) => {
        stale(why);
        if (FRESH_AFTER.has(why) && res && res.ok) openFresh();
      }, () => stale(why));
      return out;
    };
    // the modules' own announcements of new data
    if (root.document && typeof root.document.addEventListener === "function")
      for (const ev of ["kscope:ledger-ready", "kscope:project-built", "sass-history-changed",
                        "kscope:dispatch-settled"])
        root.document.addEventListener(ev, stale);
    root.KReadShare = { stale,
                        counts: () => Object.assign({ shares: shares.size, gen, window: fresh ? fresh.answers.size : null,
                                                      endedBy: Object.assign({}, endedBy) }, counts) };
  }
  if (typeof window !== "undefined") install(window);
  if (typeof module === "object" && module.exports)
    module.exports = { install, shareKey, ends, canon, SHARED, READS };
})();
