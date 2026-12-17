"use strict";
// kssession.js — window.KSession: the GPU choice of this browser ("Included GPU" or "Your Modal GPU") and the
// one choke point every request to the serve's API goes through.
//
// The wrapper below wraps the browser's own fetch before any other script loads (index.html loads this file
// first), so every wrapper loaded later (app_load.js, BuildProfile.fetch) ends in it, and so do the pair loop's go
// requests: there is no second way to the serve's API. An API request never follows a redirect, so a request's
// credentials never go where a redirect points. Every reply, API or not, is watched for a removed workspace.
//
// With Your Modal GPU on, an op the serve relays (status serve_mode.own_gpu.ops) goes through kboxlink.js
// (KboxLink.runStamped), which stamps it with a fresh job id, reads its NDJSON reply and runs the job's KernelBox
// calls on the person's own KernelBox. Every other request goes as it came, with no stamp.
//
// The choice is kept in localStorage, not beside the link in IndexedDB, because the GPU chip's first paint has to
// know it at once: a reload with Your Modal GPU chosen holds the chip's "probing…" face until the link is read,
// rather than showing the Included GPU first. IndexedDB (tx, shared with kboxlink.js) has a deadline on every open,
// so storage that does not answer never holds a request up.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root && root.document) {
    root.KSession = api;
    api.install(root);
  }
})(typeof window !== "undefined" ? window : null, function () {
  const REMOVED_HEADER = "X-KScope-Workspace-Removed";
  // Whose page this is, sent with every API request, and the front's refusal of a page that is someone else's
  // (serve/people.py PAGE_PERSON_HEADER): a tab left open by the person before must write nothing for the next one.
  const PAGE_PERSON_HEADER = "X-KScope-Page-Person", PAGE_REFUSED_HEADER = "X-KScope-Page-Refused";
  // The mark of a request sent for the person's pairing agent (serve/principal.py AGENT_HEADER), which goes behind
  // people's own work at the front, the GPU's queue and the slots kept for people. While the pair loop acts
  // (PairLoop.actorNow: its build or one of its runs, while the page holds the person's own presses), the build and
  // run ops it sends (AGENT_WORK) are marked here; a save, an edit or a read the person makes meanwhile stays theirs.
  // The pair loop marks the other requests it sends itself, and the launch pane the plan reads and saves it makes for
  // the agent, each with agentMark(), Panes.httpPost's extra argument.
  const AGENT_HEADER = "X-KScope-Agent";
  const agentMark = () => ({ headers: { "Content-Type": "application/json", [AGENT_HEADER]: "pair" } });
  const RUN_ON_KEY = "lps:run_on";               // "own" while Your Modal GPU is chosen
  const DB_NAME = "kscope-kbox", DB_STORE = "kv", IDB_WAIT_MS = 3000;

  // The page's folder: the serve's own root, under a mount such as a gateway's /lineinfo/.
  function folder(base) {
    const p = new URL(base).pathname;
    return p.slice(0, p.lastIndexOf("/") + 1);
  }
  // This serve's API path ("api/..."), or null: same origin, below the page's own folder (under a gateway's mount,
  // /lineinfo/), under api/. A root-absolute /api/ under a mount is not this serve's: no fetch shim moves it there
  // after this judgement, because the page's CSP runs no inline script and the gateway injects none into a page
  // that sends its own policy.
  function apiPath(url, base) {
    let u, b;
    try { u = new URL(String(url), base); b = new URL(base); } catch (e) { return null; }
    if (u.origin !== b.origin) return null;
    const dir = folder(base);
    if (!u.pathname.startsWith(dir)) return null;
    const rest = u.pathname.slice(dir.length);
    return /^api\//.test(rest) ? rest : null;
  }
  // A Request by its shape, so one from another realm (a same-origin frame's) keeps its own headers.
  function isRequest(v) {
    return !!v && typeof v === "object" && typeof v.url === "string" && typeof v.method === "string" &&
      !!v.headers && typeof v.headers.get === "function";
  }
  // The op an API request runs (POST api/<op>, one path segment), or null.
  function opOf(rest, method) {
    const m = String(method || "GET").toUpperCase() === "POST" ? /^api\/([A-Za-z0-9_]+)$/.exec(rest) : null;
    return m ? m[1] : null;
  }
  // The ops that need a GPU whatever their body, as serve/gpu_ops.py:GPU_OPS names them (tests/test_owngpu_node.py
  // keeps the two equal).
  const GPU_OPS = new Set(["sassrun", "trace", "project_trace", "project_run", "profile", "sass_trace", "sass_capture",
    "crossval", "ref_compare", "bench_pair", "sweep", "gpu_queue_cancel", "put_artifact", "compileiq_apply",
    "compileiq_cancel", "compileiq_capabilities", "compileiq_list", "compileiq_prepare", "compileiq_result", "compileiq_servers",
    "compileiq_start", "compileiq_status", "compileiq_validate"]);
  const AGENT_WORK = new Set(["recompile", "project_build", "recompile_upgrade", "project_build_upgrade", "ktime",
    "inline_sass", "run_result", "run_status", ...GPU_OPS]);
  // Whether op with this body runs on a GPU: serve/gpu_ops.py:gpu_use, for a body sent as text.
  function gpuWork(op, body) {
    if (GPU_OPS.has(op)) return true;
    if (!["ktime", "recompile", "recompile_upgrade", "inline_sass", "sass_textedit", "climb"].includes(op)) return false;
    let b = null;
    try { b = typeof body === "string" ? JSON.parse(body) : null; } catch (e) { b = null; }
    if (!b || typeof b !== "object" || Array.isArray(b)) b = {};
    if (op === "ktime") return !(b.check === true || b.plan_only === true || b.dry_run === true);
    if (op === "inline_sass" || op === "sass_textedit") return b.run != null;
    if (op === "climb") return b.action === "init" || b.action === "try";
    return !!b.early_run && typeof b.early_run === "object" && !Array.isArray(b.early_run);
  }
  // A body over 256 KiB is not parsed at the personal front, which charges it the costliest its op allows but for
  // what its first 8 KiB set: the kernel's name and the key that makes the op run on the GPU (serve/person_budget.py
  // HEAD_KEY and head_arguments). So the page sends those keys first, the run key null when it asks for no run, and a
  // large build that runs nothing on the GPU is charged no GPU run, and waits by its own kernel's last compile.
  // recompile_upgrade takes no early_run from the page (serve/page_surface.py), and its body is small.
  const HEAD_KEY = { recompile: "early_run", inline_sass: "run", sass_textedit: "run" };
  // In UTF-16 code units: any body of more than 256 KiB of UTF-8 is longer, as a code unit takes at most 3 bytes
  const CHARGED_FIRST_UNITS = 65536;
  // ``body`` (JSON text) with its name and op's HEAD_KEY first, or as it came when it is shorter or no JSON object.
  function chargedFirst(op, body) {
    if (typeof body !== "string" || body.length <= CHARGED_FIRST_UNITS) return body;
    let b = null;
    try { b = JSON.parse(body); } catch (e) { return body; }
    if (!b || typeof b !== "object" || Array.isArray(b)) return body;
    const first = {}, key = Object.prototype.hasOwnProperty.call(HEAD_KEY, op) ? HEAD_KEY[op] : null;
    if (Object.prototype.hasOwnProperty.call(b, "name")) first.name = b.name;
    if (key) first[key] = Object.prototype.hasOwnProperty.call(b, key) ? b[key] : null;
    return JSON.stringify(Object.assign(first, b));
  }
  // IndexedDB with a deadline on the open: a hung store refuses rather than waits.
  function openDb(idb, ms) {
    return new Promise((resolve, reject) => {
      let done = false;
      const t = setTimeout(() => { if (!done) { done = true; reject(new Error("timeout")); } }, ms);
      const end = (fn, v) => { if (!done) { done = true; clearTimeout(t); fn(v); } };
      let req;
      try { req = idb.open(DB_NAME, 1); } catch (e) { end(reject, e); return; }
      req.onupgradeneeded = () => { req.result.createObjectStore(DB_STORE); };
      req.onsuccess = () => { if (done) req.result.close(); else end(resolve, req.result); };
      req.onerror = () => end(reject, req.error || new Error("IndexedDB refused"));
      req.onblocked = () => end(reject, new Error("IndexedDB blocked"));
    });
  }

  function install(win) {
    if (win.KSession && win.KSession.raw) return win.KSession;
    const self = win.KSession || {};
    const raw = win.fetch.bind(win);             // the browser's own fetch: nothing has wrapped it yet
    self.raw = raw;
    // The person the serve stamped this page with (personstore.js), or "" on a serve without people. A stamped
    // page on which personstore.js did not run (its file failed to load) may hold the storage of the person
    // before: it drops what it can at once and uses no stored choice and no stored link. A visitor's preview
    // (data-kg-preview="1") names nobody, but its storage is taken over all the same (personstore.js VISITOR).
    const doc = win.document;
    const shellMark = (name) => (doc && doc.documentElement && doc.documentElement.getAttribute
                                 && doc.documentElement.getAttribute(name)) || "";
    const pagePerson = shellMark("data-kg-person");
    const unowned = (!!pagePerson || shellMark("data-kg-preview") === "1") && !win.PersonStore;
    if (unowned) {
      for (const area of ["localStorage", "sessionStorage"]) { try { win[area].clear(); } catch (e) { /* none */ } }
    }
    self.pagePerson = pagePerson;
    // whether this browser's storage is someone else's now (personstore.js), or cannot be told to be this page's
    // person's (a stamped page where personstore.js did not run): such a tab stores nothing more
    const storageTaken = () => unowned || !!(win.PersonStore && win.PersonStore.mine && !win.PersonStore.mine());

    // -- IndexedDB, for kboxlink.js's link and waiting setup
    let dbp = null;
    function db() {
      if (!dbp) {
        // not before this browser's storage is this person's (personstore.js): the link of the one before goes first
        const mine = unowned ? Promise.reject(new Error("this browser's storage was not cleared"))
          : win.PersonStore ? win.PersonStore.wait(IDB_WAIT_MS) : Promise.resolve();
        // a connection lets go when another tab deletes the database, so the next person's wipe never waits for it
        dbp = win.indexedDB ? mine.then(() => openDb(win.indexedDB, IDB_WAIT_MS)).then((d) => {
          d.onversionchange = () => { d.close(); dbp = null; };
          return d;
        }) : Promise.reject(new Error("no IndexedDB"));
        dbp.catch(() => { dbp = null; });
      }
      return dbp;
    }
    function tx(mode, fn) {
      // a tab whose browser now belongs to someone else (personstore.js) stores nothing more in it, asked again once
      // the database is open: someone else's sign-in may have deleted it meanwhile, and the open made it anew
      const taken = () => mode === "readwrite" && storageTaken();
      const refusal = () => Promise.reject(new Error("this browser's storage is someone else's now"));
      if (taken()) return refusal();
      return db().then((d) => (taken() ? refusal() : new Promise((resolve, reject) => {
        const t = d.transaction(DB_STORE, mode);
        const req = fn(t.objectStore(DB_STORE));
        t.oncomplete = () => resolve(req && "result" in req ? req.result : undefined);
        t.onerror = t.onabort = () => reject(t.error || new Error("IndexedDB transaction failed"));
      })));
    }

    // -- the GPU choice, for every tab of this browser (the storage event tells the others)
    const store = (() => { try { return win.localStorage; } catch (e) { return null; } })();
    // a page whose storage is not its own uses no stored choice: the demo of a person waiting for a seat keeps their
    // storage but runs on no GPU of theirs (personstore.js)
    const readChoice = () => {
      try { return !storageTaken() && store && store.getItem(RUN_ON_KEY) === "own" ? "own" : "server"; }
      catch (e) { return "server"; }
    };
    let gpu = readChoice();
    const listeners = [];
    const changed = () => { for (const fn of listeners) { try { fn(gpu); } catch (e) {} } };
    if (win.addEventListener) win.addEventListener("storage", (ev) => {
      if (ev.key !== RUN_ON_KEY && ev.key !== null) return;
      const g = readChoice();
      if (g !== gpu) { gpu = g; changed(); }
    });
    // A choice that cannot be kept is not made.
    function setGpu(choice) {
      const want = choice === "own" ? "own" : "server";
      try {
        if (storageTaken()) throw new Error("taken");     // someone else's browser now: it keeps no choice
        if (want === "own") store.setItem(RUN_ON_KEY, "own"); else store.removeItem(RUN_ON_KEY);
      } catch (e) { if (want === "own") throw new Error("storage"); }
      if (want !== gpu) { gpu = want; changed(); }
      return gpu;
    }
    // The ops the serve relays (serve_mode.own_gpu.ops), told by kboxlink.js once the status is read; null while not
    // known, and an op waits for them only while Your Modal GPU is chosen, so it never runs on the Included GPU by
    // being sent too early.
    // `read` false: the serve gave no status at all, so whether it relays is unknown, and a chosen op refuses
    // (opRequest) rather than run on the Included GPU.
    // `relays`: the serve runs GPU work on a person's own GPU at all (its status has serve_mode.own_gpu)
    let ops = null, opsKnown = null, opsUnknown = false, relays = false;
    const opsReady = new Promise((r) => { opsKnown = r; });
    function setOps(list, read) {
      relays = Array.isArray(list);
      ops = new Set(relays ? list.filter((o) => typeof o === "string") : []);
      opsUnknown = read === false;
      opsKnown();
    }
    const UNKNOWN = "This page couldn't read whether this server runs your Modal GPU, so it sent nothing. " +
      "Reload the page to try again.";
    // The op list, or the caller's own abort while it is not known yet (Stop works during the wait).
    function waitOps(signal) {
      return new Promise((ok, no) => {
        opsReady.then(ok);
        if (!signal) return;
        const stop = () => no(signal.reason || new DOMException("The operation was aborted.", "AbortError"));
        if (signal.aborted) stop(); else signal.addEventListener("abort", stop, { once: true });
      });
    }
    async function opRequest(input, init, op) {
      const K = win.KboxLink;
      if (gpu !== "own" || !K || !K.runStamped) return raw(input, init);
      if (ops === null) await waitOps(init.signal);
      if (gpu === "own" && opsUnknown)
        return new Response(JSON.stringify({ ok: false, code: "page_gpu_status_unknown", error: UNKNOWN }),
                            { status: 503, headers: { "Content-Type": "application/json" } });
      if (gpu === "own" && ops.has(op)) return K.runStamped(input, init, raw);
      // a GPU op this serve does not relay is refused here, never sent to the Included GPU behind the chip's back
      if (gpu === "own" && relays && K.serverOnly && gpuWork(op, init.body)) return K.serverOnly(op);
      return raw(input, init);
    }

    // A release drains the serve before it restarts it (serve/drain.py), and an op sent meanwhile meets 503
    // serve_draining. The page never shows that as an error: one line says the serve is restarting, and the op is
    // sent again once the serve answers GET api/status and no longer drains, read every retry_after_s (at most
    // every 5 s), for as long as it drains and for at most 3 minutes while it is down. The op goes again only to a
    // serve that answered, so a reply lost after the op ran is never taken for a refusal. The press's
    // cancel (kscope:press-cancel with its cancel_id) ends the wait with a 409 cancelled, because the restarted serve
    // never saw that op. A cancel while a resend is out takes the line down at once but waits for that resend's
    // reply, as for any send: the press's POST api/cancel stops the op at the serve, or refuses it when it arrives.
    // A body that cannot be sent twice (a Request) is not retried.
    // A GPU run that could not finish before a release's announced restart meets 503 release_soon before the drain
    // begins (serve/release_notice.py, docs/release/the host_RELEASE_WINDOW.md): it waits in the same way, and is sent
    // again once the restarted serve answers.
    const DOWN_RETRY_MS = 180000, DRAIN_POLL_MS = 5000, RELEASE_GRACE_S = 60;
    const WAITS = new Set(["serve_draining", "release_soon"]);
    async function drainingReply(res) {
      if (!res || res.status !== 503 || !res.clone) return null;
      try { const j = await res.clone().json(); return j && WAITS.has(j.code) ? j : null; }
      catch (e) { return null; }
    }
    let restarting = 0;
    function restartLine(delta, code) {
      restarting += delta;
      const doc = win.document;
      if (!doc || !doc.body || !doc.getElementById) return;
      let el = doc.getElementById("serveRestarting");
      if (!restarting) { if (el && el.remove) el.remove(); return; }
      if (el) return;
      el = doc.createElement("div");
      el.id = "serveRestarting";
      el.className = "diffbanner";
      el.setAttribute("role", "status");
      el.textContent = code === "release_soon"
        ? "CUDA Explorer restarts soon for an update, so this run waits and is sent again after the restart."
        : "The serve is restarting for a release; your request will be sent again by itself.";
      doc.body.appendChild(el);
    }
    function pause(ms, signal, cancelled) {
      return new Promise((ok, no) => {
        const t = setTimeout(ok, ms);
        cancelled.wake = () => { clearTimeout(t); ok(); };
        if (!signal) return;
        const stop = () => { clearTimeout(t); no(signal.reason || new DOMException("The operation was aborted.", "AbortError")); };
        if (signal.aborted) stop(); else signal.addEventListener("abort", stop, { once: true });
      });
    }
    function cancelIdOf(body) {
      try { const b = typeof body === "string" ? JSON.parse(body) : null; return b && b.cancel_id ? String(b.cancel_id) : null; }
      catch (e) { return null; }
    }
    const CANCELLED_REPLY = () => new Response(JSON.stringify({ ok: false, stage: "cancelled", code: "cancelled",
      error: "cancelled while the serve restarted for a release; it was never sent to the restarted serve" }),
      { status: 409, headers: { "Content-Type": "application/json" } });
    // "up", "draining" or "down" (no answer in STATUS_READ_MS, or not the serve's). The press's cancel and Stop
    // abort the read, so a status read that never answers holds neither them nor the 3 minutes.
    const STATUS_READ_MS = 10000;
    // A read made while a run waits for an announced restart (poll) is marked as a poll, so it neither wakes the
    // person's resting serve nor counts as their activity, as the page's own status poll is (wsdata.js).
    async function serveState(statusUrl, signal, cancelled, poll) {
      const ctl = new AbortController();
      const timer = setTimeout(() => ctl.abort(), STATUS_READ_MS);
      const stop = () => ctl.abort();
      if (signal) signal.addEventListener("abort", stop, { once: true });
      cancelled.wake = stop;
      try {
        const r = await raw(statusUrl, { cache: "no-store", signal: ctl.signal, redirect: "error",
                                         headers: poll ? { "X-KScope-Poll": "1" } : {} });
        if (!r || r.status !== 200) return "down";
        const st = await r.json();
        return st && st.draining ? "draining" : "up";
      } catch (e) {
        if (signal && signal.aborted) throw e;
        return "down";
      } finally {
        clearTimeout(timer);
        if (signal) signal.removeEventListener("abort", stop);
      }
    }
    async function throughDrain(send, signal, body, url) {
      // the press's cancel counts from the first send, so one pressed before the first refusal is kept too
      const cid = cancelIdOf(body), cancelled = { now: false, wake: null };
      const onCancel = (ev) => {
        if (cid && ev && ev.detail && String(ev.detail.cid) === cid) { cancelled.now = true; if (cancelled.wake) cancelled.wake(); }
      };
      const doc = win.document;
      if (cid && doc && doc.addEventListener) doc.addEventListener("kscope:press-cancel", onCancel);
      try {
        return await drainWait(send, signal, url, cancelled);
      } finally {
        if (cid && doc && doc.removeEventListener) doc.removeEventListener("kscope:press-cancel", onCancel);
      }
    }
    // The personal front holds only so much of its requests' bodies at once, of one person's and of everyone's, so
    // many over 256 KiB, and so many of one person's requests while it receives them or they wait (serve/people.py
    // HeldBodies), and refuses one more with 503 held_bodies_busy, large_bodies_busy or requests_busy before reading
    // any of it. The page sends such an op again after the refusal's Retry-After, quietly, for up to BUSY_RETRY_MS, and
    // then shows the refusal. No sleep runs past that minute and nothing is sent after it. Stop, a newer request that
    // supersedes it (its signal) and the press's cancel end the wait, as they end a drain's.
    const BUSY_RETRY_MS = 60000, BUSY_CODES = new Set(["held_bodies_busy", "large_bodies_busy", "requests_busy"]);
    async function busyReply(res) {
      if (!res || res.status !== 503 || !res.clone) return null;
      try { const j = await res.clone().json(); return j && BUSY_CODES.has(j.code) ? j : null; }
      catch (e) { return null; }
    }
    async function sendTaken(send, signal, cancelled) {
      const until = Date.now() + BUSY_RETRY_MS;
      let res = await send();
      for (let busy = await busyReply(res); busy && Date.now() < until; busy = await busyReply(res)) {
        const header = Number(res.headers && res.headers.get && res.headers.get("Retry-After"));
        const wait = Math.min(30, header > 0 ? header : Number(busy.retry_after_s) || 5);
        if (cancelled.now) return CANCELLED_REPLY();
        const wake = cancelled.wake;
        const spread = 1000 * wait * (1 + Math.random() / 4);                      // apart, so a burst spreads out
        await pause(Math.max(0, Math.min(spread, until - Date.now())), signal, cancelled);
        cancelled.wake = wake;
        if (cancelled.now) return CANCELLED_REPLY();
        if (Date.now() >= until) return res;
        res = await send();
      }
      return res;
    }
    async function drainWait(send, signal, url, cancelled) {
      let res = await sendTaken(send, signal, cancelled);
      const first = await drainingReply(res);
      if (!first) return res;
      if (cancelled.now) return CANCELLED_REPLY();
      const wait = Math.min(DRAIN_POLL_MS, 1000 * (Number(first.retry_after_s) || 5));
      // F4: an op name may hold digits (h5_case_compare), as opOf reads it
      const statusUrl = String(url).replace(/api\/[A-Za-z0-9_]+(?:[?#].*)?$/, "api/status");
      let downSince = null, shown = true;
      // A run held for a release's announced restart (release_soon) is sent again only once the restart shows (the
      // serve draining or down) or a minute after its announced time (a release called off), because a send before
      // then meets the same refusal. A drain's refusal is sent again as soon as the serve is up.
      let held = null;
      const holdFor = (j) => {
        held = j.code !== "release_soon" ? null
          : Date.now() + 1000 * ((Number(j.restart_in_s) || 0) + RELEASE_GRACE_S);
      };
      holdFor(first);
      const hide = () => { if (shown) { shown = false; restartLine(-1); } };
      restartLine(1, first.code);
      try {
        for (;;) {
          if (cancelled.now) return CANCELLED_REPLY();    // pressed while a resend was out too
          await pause(wait, signal, cancelled);
          if (cancelled.now) return CANCELLED_REPLY();
          const state = await serveState(statusUrl, signal, cancelled, held !== null);
          if (cancelled.now) return CANCELLED_REPLY();    // pressed while the status read was out
          if (state !== "up") held = null;                     // the restart is under way
          if (state === "draining") { downSince = null; continue; }               // no bound while it drains
          if (state === "down") {
            if (downSince === null) downSince = Date.now();
            if (Date.now() - downSince > DOWN_RETRY_MS) return res;
            continue;
          }
          if (held !== null && Date.now() < held) continue;   // up, and the announced restart has not come yet
          cancelled.wake = hide;                               // the serve answers a cancelled resend itself
          res = await sendTaken(send, signal, cancelled);
          const again = await drainingReply(res);
          if (!again) return res;                              // the serve's answer, whatever it is
          downSince = null;                                    // a new drain or notice began: wait for it too
          holdFor(again);
        }
      } finally {
        hide();
      }
    }

    function prepared(input, init) {
      const headers = new Headers((init && init.headers) || (isRequest(input) ? input.headers : undefined));
      if (pagePerson) headers.set(PAGE_PERSON_HEADER, pagePerson);
      // an API request never follows a redirect, so its credentials never go where the redirect points
      return Object.assign({}, init || {}, { headers, redirect: "error" });
    }
    // A person whose workspace was removed gets 410 with this header on every request (serve/people.py). The page
    // reloads once, and the reload shows the serve's own page, which says why and offers a new workspace.
    // A page that someone else opened gets 409 with PAGE_REFUSED_HEADER, and reloads as whoever is signed in now.
    let removed = false;
    function watch(res) {
      if (!removed && res && ((res.status === 410 && res.headers.get(REMOVED_HEADER))
                              || (res.status === 409 && res.headers.get(PAGE_REFUSED_HEADER)))) {
        removed = true;
        win.location.reload();
      }
      return res;
    }
    // -- the page's settled signal, so a test waits for the page's requests rather than a fixed time.
    // Every request through this fetch counts from when it is sent until its reply arrives, and a body read started
    // with json(), text(), arrayBuffer() or blob(), or a reader taken from its body, counts until it ends, so a reply
    // counts until its caller has it. The long polls stay open on purpose, so they never count.
    // settled() resolves once nothing counts and nothing new was sent across one painted frame, so a reply's own
    // follow-up request counts as part of the same wait. It does not see a request that a timer will send later,
    // unless the caller holds the wait open (hold).
    const LONG_POLL = /^api\/(watch|import_events|activity|build_watch)(\?|$)/;
    const open = new Map();                      // a token for each request or body read still counting -> its URL
    let sends = 0, nextToken = 0;
    const idle = [];
    function hold(url) {
      const token = ++nextToken;
      open.set(token, url);
      return () => {
        if (!open.delete(token)) return;
        if (!open.size) idle.splice(0).forEach((resolve) => resolve());
      };
    }
    function counted(url, p) {
      sends++;
      const release = hold(url);
      return p.then((res) => {
        for (const m of ["json", "text", "arrayBuffer", "blob"]) {
          const read = res && res[m];
          if (typeof read !== "function") continue;
          res[m] = function () {
            const done = hold(url);
            return read.apply(res, arguments).finally(done);
          };
        }
        const body = res && res.body;
        if (body && typeof body.getReader === "function") {
          const getReader = body.getReader;
          body.getReader = function () {
            const reader = getReader.apply(body, arguments);
            const done = hold(url);
            const { read, cancel, releaseLock } = reader;
            reader.read = function () {
              return read.apply(reader, arguments).then((r) => { if (!r || r.done) done(); return r; },
                                                         (e) => { done(); throw e; });
            };
            reader.cancel = function () { done(); return cancel.apply(reader, arguments); };
            reader.releaseLock = function () { done(); return releaseLock.apply(reader, arguments); };
            return reader;
          };
        }
        release();
        return res;
      }, (e) => { release(); throw e; });
    }
    // One painted frame and the task after it, so the callbacks a reply's paint runs have had their turn.
    const frame = () => new Promise((resolve) => {
      const after = () => setTimeout(resolve, 0);
      if (typeof win.requestAnimationFrame === "function" && !(win.document && win.document.hidden))
        win.requestAnimationFrame(after);
      else after();
    });
    async function settled() {
      for (;;) {
        if (open.size) await new Promise((resolve) => idle.push(resolve));
        const seen = sends;
        await frame();
        if (!open.size && sends === seen) return;
      }
    }
    // A read off the SASS listing's path waits for the page's first listing (app_sass.js SassFirst): on a cold
    // serve these reads waited over 10 s for the lane worker, each holding one of the six connections a browser opens
    // to the serve, so the listing's columns queued behind them until the listing's hold gave up. A press, a write,
    // a page with no listing, and a read after the first listing go at once. SassFirst opens by itself 12 s after its
    // first wait at the latest.
    const AFTER_SASS = new Set(["launch_spec", "sass_textedit", "power_get", "profile_get", "readback_preview"]);
    function waitsForSass(op, body) {
      const first = win.SassFirst;
      if (!AFTER_SASS.has(op) || !first || first.done() || typeof body !== "string") return false;
      let b = null;
      try { b = JSON.parse(body); } catch (e) { return false; }
      if (!b || typeof b !== "object" || b.cancel_id) return false;
      if (op === "sass_textedit")       // a dump, or a check of an edit that changes nothing (sasseditchecks.js's vsass)
        return b.dump_only === true || b.dry_run === true || !!(b.vsass && b.vsass.dry_run === true);
      if (op === "launch_spec") return !["launch", "build", "clear", "seed"].some((k) => k in b);   // a read
      return true;
    }
    // the first listing, or the caller's abort, whichever comes first
    function afterSass(signal) {
      return new Promise((go) => {
        if (signal && signal.aborted) return go();
        const abort = () => go();
        if (signal) signal.addEventListener("abort", abort, { once: true });
        win.SassFirst.wait().then(() => { if (signal) signal.removeEventListener("abort", abort); go(); });
      });
    }
    win.fetch = function (input, init) {
      const url = typeof input === "string" ? input : input && (input.url || input.href || String(input));
      const rest = apiPath(url, win.location.href);
      if (rest == null) return counted(url, raw(input, init).then(watch));
      const sent = prepared(input, init);
      const op = opOf(rest, (init && init.method) || (isRequest(input) ? input.method : "GET"));
      if (op && typeof sent.body === "string") sent.body = chargedFirst(op, sent.body);
      const pair = win.PairLoop;
      if (op && AGENT_WORK.has(op) && pair && typeof pair.actorNow === "function" && pair.actorNow() === "agent")
        sent.headers.set(AGENT_HEADER, "pair");
      const send = () => (op && !isRequest(input) ? throughDrain(() => opRequest(input, sent, op), sent.signal, sent.body, url)
                          : op ? opRequest(input, sent, op) : raw(input, sent));
      const p = (op && !isRequest(input) && waitsForSass(op, sent.body) ? afterSass(sent.signal).then(send) : send())
        .then(watch);
      return LONG_POLL.test(rest) ? p : counted(url, p);
    };
    // hold(what) counts a wait that is no request, such as a press polling its pending run between reads
    // (sassedit.js postPress), until the function it returns is called.
    Object.assign(self, { gpu: () => gpu, setGpu, setOps, tx, onChange: (fn) => { listeners.push(fn); },
                          settled, hold, inFlight: () => [...open.values()] });
    return self;
  }

  return { install, apiPath, isRequest, opOf, gpuWork, chargedFirst, GPU_OPS, AGENT_WORK, agentMark };
});
