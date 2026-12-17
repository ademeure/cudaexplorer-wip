"use strict";
// Panes' foundation: escaping, per-page storage keys, the JSON transport, a press's cancel id, the
// memoized /api/status probe, coalesced patch and shared reads, and small DOM helpers.
(function () {
  let noteIsaBase;
  function bind(h) {
    ({ noteIsaBase } = h);
  }
  // fmt.js escHtml, re-exported as Panes.esc; the fallbacks keep panes.js loadable without fmt.js
  const esc = (typeof escHtml === "function") ? escHtml :
    (s) => String(s).replace(/[&<>"']/g,
      (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;",
               '"': "&quot;", "'": "&#39;"}[c]));
  const hex = (a) => "0x" + (a >>> 0).toString(16).padStart(4, "0");
  // lps2: retired layout state saved under the old key when the default order changed
  const LS = (k) => `lps2:${location.pathname}:${k}`;

  function lsGet(key, dflt) {
    try { const v = localStorage.getItem(key); return v == null ? dflt : JSON.parse(v); }
    catch (e) { return dflt; }
  }
  function lsSet(key, v) { try { localStorage.setItem(key, JSON.stringify(v)); } catch (e) { /* private mode */ } }
  function lsDel(key) { try { localStorage.removeItem(key); } catch (e) { /* private mode */ } }

  // One way to reach a JSON endpoint: it never throws and never decides (a 404 means different things to different
  // callers). Reply: {sent (false only when fetch threw), ok, status, parsed, json (else null), err, perr, res}.
  // An AbortError arrives as {sent:false, err} before the request left and {sent:true, perr} when the body read is
  // cut; a caller that re-throws one (fetchSectioned) checks both. `sent`: the reply of `url` asked for already (one of
  // the boot's early reads, bootreads.js), read here as if this call had asked for it.
  //
  // The personal front refuses a person's requests past their rate with 429 too_fast and a Retry-After (tooFast,
  // serve/person_rate.py). The page's own requests wait that out rather than fail: such a request waits the
  // Retry-After and goes again, for RATE_PATIENCE_MS in all, and while the latest such wait lasts, every other one waits
  // before it goes, so the page's automatic reads and builds queue behind the rate instead of each being refused. A
  // new account's first load lost its source reference's build this way ("Cannot compare (source ref): Too many
  // requests from your workspace at once", refcompare.js buildStated). A press (`opts.press`, set by httpPost for a body
  // with a press's cancel id, and for every cancel) is answered at once as before, so its Stop stays its person's
  // (sassedit_press.js postPress) and a Stop's cancel by name never lands late on the kernel's next run
  // (launchrun.js). The request's abort ends a wait at once, and the request then fails as an aborted one does.
  const RATE_PATIENCE_MS = 60000;
  let rateHoldUntil = 0;        // the Date.now() until which the page's own requests wait
  async function httpJson(url, opts, sent) {
    const patient = !(opts && opts.press), signal = opts && opts.signal;
    const until = Date.now() + RATE_PATIENCE_MS;
    for (;;) {
      // a later refusal can lengthen the hold while this one waits, so the hold is read again on waking, up to this
      // request's own patience
      while (patient && !sent && rateHoldUntil > Date.now() && Date.now() < until && !(signal && signal.aborted))
        await rateWait(Math.min(rateHoldUntil, until) - Date.now(), signal);
      const t = await httpOnce(url, opts, sent);
      sent = null;
      const fast = patient && t.status === 429 ? tooFast(429, t.json, t.res) : null;
      if (!fast || fast.wait < 0 || Date.now() + fast.wait > until) return t;
      rateHoldUntil = Math.max(rateHoldUntil, Date.now() + fast.wait);
      await rateWait(fast.wait, signal);
    }
  }
  // Resolves after `ms`, or at once when it is not positive or `signal` aborts.
  function rateWait(ms, signal) {
    return new Promise((go) => {
      if (!(ms > 0) || (signal && signal.aborted)) { go(); return; }
      const done = () => { clearTimeout(timer); if (signal) signal.removeEventListener("abort", done); go(); };
      const timer = setTimeout(done, ms);
      if (signal) signal.addEventListener("abort", done);
    });
  }
  async function httpOnce(url, opts, sent) {
    let res;
    try { res = await (sent || (typeof KNet !== "undefined" && KNet && KNet.profiledFetch ? KNet.profiledFetch : ((typeof BuildProfile !== "undefined" && BuildProfile && BuildProfile.fetch) ? BuildProfile.fetch : fetch))(url, opts)); }
    catch (e) {
      return { sent: false, ok: false, status: 0, parsed: false, json: null,
               err: e, perr: null, res: null };
    }
    let json = null, parsed = false, perr = null;
    // `parseJson`: a caller that reads the reply's text itself (sweepedit.js keeps a decimal such as 2.0 a decimal)
    try { json = opts && opts.parseJson ? opts.parseJson(await res.text()) : await res.json(); parsed = true; }
    catch (e) { perr = e; }                 // absent body, or not JSON at all
    // every status read the page makes says whether the serve is still the one that served this page
    if (url === "api/status" && res.ok && json) noteIdentity(json);
    return { sent: true, ok: res.ok, status: res.status, parsed, json,
             err: null, perr, res };
  }
  // `extra` merges in the cache mode or an AbortSignal; the body passes through as given. A body with a press's
  // cancel id (withCancelId) is a press, which httpJson answers at once when the rate refuses it, and so is every
  // cancel: a Stop's fallback by kernel name (launchrun.js) that waited out the rate could stop the kernel's next run.
  function httpPost(url, body, extra) {
    return httpJson(url, Object.assign({
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      press: url === "api/cancel" || !!body && typeof body === "object" && typeof body.cancel_id === "string",
    }, extra || {}));
  }
  // One /api/<op> POST and its answer: the serve's reply as sent, or the transport's refusal in one wording,
  // {ok: false, stage: "unreachable" | "malformed", error}. Through httpPost, so BuildProfile times it.
  async function op(name, body, extra) {
    const t = await httpPost("api/" + name, body || {}, extra);
    if (!t.sent) return { ok: false, stage: "unreachable", error: "the serve did not answer" };
    if (t.parsed && t.json === null) return { ok: false, stage: "malformed", error: "the serve sent an empty reply" };
    if (!t.parsed || typeof t.json !== "object")
      return { ok: false, stage: "malformed", error: "the serve answered HTTP " + t.status + " with no JSON" };
    return t.json;
  }
  // The latest request for one purpose wins: the page's one way to drop a late reply. begin() supersedes the request
  // before it, aborting its signal, and returns the new request's ticket {signal, live()}. The caller hands the signal
  // to its fetch and asks live() after each await, dropping the reply once it is false. cancel() supersedes with no new
  // request, and now() is the newest ticket, for a caller that only asks whether anything began since.
  function latest() {
    let ac = null, cur = null;
    function begin() {
      if (ac) ac.abort();
      ac = new AbortController();
      const t = { signal: ac.signal, live: () => cur === t };
      return (cur = t);
    }
    begin();
    return { begin, cancel() { begin(); }, now: () => cur };
  }
  // A launch-pane press mints one `cancel_id` that every op copies, so one POST
  // /api/cancel stops the chain. `L` is the press's bag or the bare id, never module state: an automatic build shares
  // these helpers and must not carry a press's id. The server takes 1..64 chars.
  function withCancelId(body, L) {
    const id = typeof L === "string" ? L
      : (L && typeof L === "object") ? L.cancel_id : null;
    if (body && typeof body === "object" && typeof id === "string" &&
        id.length >= 1 && id.length <= 64)
      body.cancel_id = id;
    return body;
  }
  // 409 {stage: "cancelled"}: killed by /api/cancel or refused by a tombstone. An engine sends no next leg.
  function cancelledReply(status, json) {
    return status === 409 && !!json && typeof json === "object" &&
      json.stage === "cancelled";
  }
  // A response's Retry-After in milliseconds, given in seconds or as an HTTP date, or null when it gives none.
  function retryAfterMs(res) {
    const said = res && res.headers && typeof res.headers.get === "function" ? res.headers.get("Retry-After") : null;
    if (said === null || said === undefined || String(said).trim() === "") return null;
    const seconds = Number(said);
    if (Number.isFinite(seconds)) return seconds >= 0 ? 1000 * seconds : null;
    const at = Date.parse(said);
    return Number.isNaN(at) ? null : Math.max(0, at - Date.now());
  }
  // The personal front refuses a person's requests past their rate with 429 {code: "too_fast", error} and a
  // Retry-After (serve/person_rate.py). Such a reply, when its sentence is not blank -> {error, wait}: the front's own
  // sentence, which the page shows, and the ms to wait before the one time the page asks again, or -1 when the
  // Retry-After is missing or over 10 s. Any other reply -> null, so its caller does what it did before. Callers ask
  // only for a 429, so the node tests that lift a caller alone never reach it.
  function tooFast(status, json, res) {
    if (status !== 429 || !json || json.code !== "too_fast" ||
        typeof json.error !== "string" || !json.error.trim()) return null;
    const ms = retryAfterMs(res);
    return { error: json.error, wait: ms !== null && ms <= 10000 ? ms : -1 };
  }
  // The cancel ids of the presses stopped since the page loaded, so a press whose Stop came before its pressWatch (a
  // build-first press stopped while its build's answer travels back) still counts as stopped. The 64 latest, as
  // livearmed.js keeps its own record. With no document (a node test) nothing is recorded.
  const STOPPED = new Set();
  if (typeof document !== "undefined" && document && typeof document.addEventListener === "function")
    document.addEventListener("kscope:press-cancel", (ev) => {
      const id = ev && ev.detail ? ev.detail.cid : null;
      if (typeof id !== "string" || !id) return;
      STOPPED.add(id);
      if (STOPPED.size > 64) STOPPED.delete(STOPPED.values().next().value);
    });
  // Hears the Stop of the press whose cancel id is `cid` (its Stop sends kscope:press-cancel, as launchpane.js and
  // launchrun.js do) from now until end(), which the caller calls on every exit, and starts stopped when that Stop
  // came earlier (STOPPED). pause(ms) waits `ms`: true when the wait ran out, false when the press was stopped first,
  // and false at once when its Stop came before the wait. With no document (a node test) there is no Stop to hear.
  function pressWatch(cid) {
    const doc = typeof document !== "undefined" && document && document.removeEventListener ? document : null;
    let stopped = STOPPED.has(String(cid)), wake = null;
    const hear = (ev) => {
      if (!ev || !ev.detail || String(ev.detail.cid) !== String(cid)) return;
      stopped = true;
      if (wake) wake();
    };
    if (doc) doc.addEventListener("kscope:press-cancel", hear);
    const pause = (ms) => new Promise((go) => {
      if (stopped) { go(false); return; }
      const t = setTimeout(() => { wake = null; go(true); }, ms);
      wake = () => { clearTimeout(t); wake = null; go(false); };
    });
    return { pause, end: () => { if (doc) doc.removeEventListener("kscope:press-cancel", hear); } };
  }

  // The page's one serve status, which readers take through onStatus and statusSync: undefined until a read answers,
  // null when the first read failed and none has landed since, else the one object every module holds.
  let statusProbe = null;
  let statusNow;
  const statusSync = () => statusNow;
  // Why a request body cannot be posted (a promise of the reason, or null). The serve reads at most /api/status
  // sass_pipe.max_request_bytes and refuses a longer body unread (413) after the whole upload, which a proxy can turn
  // into a reply the page cannot read, so the page says so at once. It waits for the status when that has not landed
  // yet (a page opened straight on a megakernel); a page with no status knows no limit and posts. `text` is the JSON
  // as the caller posts it: its UTF-8 size counts, and so does the req_id the transport adds (BuildProfile.fetch).
  async function overCap(text) {
    const st = statusNow === undefined ? await probeStatus() : statusNow;
    const cap = st && st.sass_pipe && st.sass_pipe.max_request_bytes;
    const stamp = typeof BuildProfile !== "undefined" && BuildProfile.reqIdBytes ? BuildProfile.reqIdBytes() : 0;
    if (!Number.isInteger(cap) || cap <= 0 || text.length * 3 + stamp <= cap) return null;  // 3 bytes a UTF-16 unit
    const n = new TextEncoder().encode(text).length + stamp, mb = (x) => (x / 1048576).toFixed(1) + " MB";
    return n > cap ? `this function's listing is ${mb(n)} as a request, over the serve's ${mb(cap)} limit` : null;
  }
  const allowRun = () => !!(statusNow && statusNow.allow_run);   // the serve answered and builds, edits and runs
  // A visitor's preview of one example kernel (docs/VISITOR_PREVIEW.md): the door answers a recorded set of reads and
  // refuses the rest, so the page sends no write and polls nothing (preview.js). The one test of it on the page. The
  // door stamps the shell (<html data-kg-preview="1">), so the page knows from its first line; its status says so too.
  // A shell that names a person (data-kg-person, personstore.js) is never a preview: when such a page's status says
  // preview, the person's session ran out on a door that shows one, and the page must reach the door's 401s, which
  // take it to the sign-in page (signout.js), not turn into a read-only preview on a dead session.
  const shellMark = (name) => (typeof document === "object" && document.documentElement?.getAttribute?.(name)) || "";
  const STAMPED = shellMark("data-kg-preview") === "1";
  const PERSON = shellMark("data-kg-person");
  const preview = () => STAMPED || (!PERSON && !!(statusNow && statusNow.preview === true));
  // The one place the status reaches UICaps, which answers every KSettings `capability:` lookup.
  function adoptStatus(st) {
    if (window.UICaps) UICaps.adopt(st);
    // the phased-timing numbers take their bounds from the server's block, before any reader of this status runs
    if (window.KSettings && KSettings.installPhasedBounds) KSettings.installPhasedBounds(st && st.phased_timing);
    scheduleRecheck(st);
  }
  // The serve's identity (serve/page_identity.py) against the page's own, which the shell stamps in a meta tag. They
  // differ once the serve restarted on other code or its web UI files changed, so the page on screen is not the one
  // this serve hands out now, and a bar offers the reload. httpJson checks every status read the page makes through
  // it, so the bar comes with the next one: the workspace item's, which also reads when a hidden tab comes back, a
  // setting's re-read or a capability's. A page with no stamp or a status with no identity says nothing. The bar, once
  // hidden, stays hidden until the serve's identity changes again.
  let identityHidden = "";
  function noteIdentity(st) {
    const meta = typeof document !== "undefined" && document.querySelector
      ? document.querySelector('meta[name="kg-identity"]') : null;
    const mine = (meta && meta.content) || "";
    const now = st && typeof st.identity === "string" ? st.identity : "";
    if (!mine || !now || now === mine || now === identityHidden || document.getElementById("ksReloadBar")) return;
    const bar = document.createElement("span");
    bar.id = "ksReloadBar";
    bar.className = "ks-note ksn-wrap ksn-info";
    bar.setAttribute("role", "status");
    bar.innerHTML = `<span class="ksn-ico" aria-hidden="true">&#8635;</span><span class="ksn-txt">The serve changed ` +
      `since this page loaded, with new code or new page files. Reload to match it.` +
      // a person pairing with an agent wants to know the folder comes back
      (window.PairLoop && PairLoop.attached && PairLoop.attached()
        ? " Your agent folder pairs again after the reload, or once you press Re-allow." : "") +
      `</span><button type="button" class="ksn-act" id="ksReloadNow">Reload</button>` +
      `<button type="button" class="ksn-x" title="hide this notice" aria-label="hide this notice">&#10005;</button>`;
    bar.querySelector("#ksReloadNow").onclick = () => location.reload();
    bar.querySelector(".ksn-x").onclick = () => { identityHidden = now; bar.remove(); };
    (document.getElementById("ksNotices") || document.body).appendChild(bar);
  }
  // A capability still probing (`crossval.<check>_checking`, or phased timing's block while the serve's one probe of
  // the KernelBox server runs) is neither available nor not: re-read the status, backing off to 4 s for RECHECK_FAST
  // reads, then every 30 s while it says checking. The phased block is replaced whole on each read, so one that comes
  // back unavailable stops the loop.
  const RECHECK_FAST = 40, RECHECK_SLOW_MS = 30000;
  let recheckTimer = null, recheckN = 0;
  function statusChecking(st) {
    const cv = st && st.crossval;
    const pt = st && st.phased_timing;
    return (!!cv && typeof cv === "object" &&
      Object.keys(cv).some(k => k.endsWith("_checking") && cv[k] === true)) ||
      // the page's own checking blocks (kboxlink.js, Your Modal GPU) are announced again when its ask lands
      (!!pt && typeof pt === "object" && pt.checking === true && pt.kernelbox !== "page");
  }
  function scheduleRecheck(st) {
    if (recheckTimer || preview()) return;      // a visitor's preview reads its status once
    if (!statusChecking(st)) { recheckN = 0; return; }
    const ms = recheckN < RECHECK_FAST
      ? Math.min(250 * Math.pow(2, recheckN), 4000) : RECHECK_SLOW_MS;
    recheckN++;
    // the timer stays set across its read, so the read's own adoptStatus schedules nothing: one chain
    recheckTimer = setTimeout(async () => {
      await refreshStatus().catch(() => null);
      recheckTimer = null;
      scheduleRecheck(statusNow);
    }, ms);
  }
  // Whether a timed status read is due or in flight. Its landing repaints every reader of the status (the launch bar
  // among them), so a test that changes the page by hand waits until none is (test_exec_layout_ui.py).
  const statusRecheckPending = () => recheckTimer !== null;
  async function readStatus() {
    // the front's refusal past the person's request rate is asked again after its Retry-After (httpJson)
    const t = await httpJson("api/status", { cache: "no-store" });
    const st = t.ok ? t.json : null;
    return st && st.schema === "lineinfo-split/serve-status@1" ? st : null;
  }
  // A reply lands in the one object. Only the first read's failure says "no serve", and only while nothing has landed.
  function landStatus(st) {
    if (st && statusNow) Object.assign(statusNow, st);
    else if (st || statusNow === undefined) { statusNow = st; statusProbe = Promise.resolve(st); }
    else return statusNow;
    layBlocks(statusNow, st);
    adoptStatus(statusNow);
    return statusNow;
  }
  // The first read announces nothing: its readers await it.
  function probeStatus() {
    if (!statusProbe) statusProbe = readStatus().then(landStatus);
    return statusProbe;
  }
  // fn(status, came) on the first read (null when it failed; at once for a late reader) and on each later read that
  // lands, so a serve that answers late brings every reader back. `came` marks the first call with a status.
  function onStatus(fn) {
    let had = false;
    const take = (st) => { const came = !!st && !had; had = had || !!st; fn(st || null, came); };
    // the status now, never the first read's own answer: a refresh that landed meanwhile is newer than its null
    probeStatus().then(() => take(statusNow));
    if (typeof document !== "undefined") document.addEventListener("kscope:status", (e) => take(e.detail));
  }
  // A server setting change, a recheck or a reader that found no serve reads the status again; `kscope:status` repaints.
  async function refreshStatus() {
    const st = await readStatus();
    if (!st) return statusNow || null;
    landStatus(st);
    if (typeof noteIsaBase === "function") noteIsaBase();
    announceStatus();
    return statusNow;
  }
  function announceStatus() {
    try { document.dispatchEvent(new CustomEvent("kscope:status", { detail: statusNow })); }
    catch (e) { /* a listener threw: not the probe's business */ }
  }
  // The KernelBox blocks of the status: the serve's own, or the ones Your Modal GPU's owner (kboxlink.js) puts in
  // their place because the person's own KernelBox runs the GPU work. Every read lays them over the serve's reply here,
  // so the status object every module holds is always the merged one, and the serve's last copies are kept so that
  // dropping the overlay gives them back without a read.
  const KBOX_BLOCKS = ["phased_timing", "power_samples"];
  let servedBlocks = {}, overBlocks = null;
  function layBlocks(st, reply) {
    if (!st) return;
    // a block the serve stopped sending is gone, not still checking (Object.assign keeps a key the reply lacks);
    // so is a raw-readings offer, so a server that stopped listing it is never asked for raw readings
    if (reply) {
      servedBlocks = {};
      for (const k of KBOX_BLOCKS) if (k in reply) servedBlocks[k] = reply[k];
    }
    for (const k of KBOX_BLOCKS) {
      const v = overBlocks && k in overBlocks ? overBlocks[k] : servedBlocks[k];
      if (v === undefined) delete st[k]; else st[k] = v;
    }
  }
  // `blocks` ({phased_timing, power_samples}) replaces the serve's blocks on this and every later status, and null
  // gives the serve's back; the status is adopted and announced again either way.
  function overlayStatus(blocks) {
    overBlocks = blocks && typeof blocks === "object" ? blocks : null;
    if (!statusNow) return;
    layBlocks(statusNow, null);
    adoptStatus(statusNow);
    announceStatus();
  }
  // A cpu-only server (KG_CPU_ONLY, `serve --cpu-only`) runs nothing on a GPU: its builds, views and edits work, and
  // no pane offers a GPU verb or asks KernelBox anything. The one gate: no pane reads serve_mode itself.
  // Before its first status, the page knows the mode from the shell: a cpu-only serve marks <html data-kg-cpu-only>.
  // A visitor's preview keeps to the mark: its status was recorded on another serve and says no mode, and the door
  // marks the shell when its own box is cpu-only (door_preview.py Snapshot.for_box).
  function cpuOnly(st) {
    if (!st || (st.preview === true && !st.serve_mode)) return typeof document !== "undefined"
      && !!document.documentElement && document.documentElement.getAttribute("data-kg-cpu-only") === "1";
    return !!(st.serve_mode && st.serve_mode.cpu_only === true);
  }
  // The mode now: the status the page holds, else the shell's mark. Modules read this one, never a copy of the rule.
  const cpuOnlyNow = () => cpuOnly(statusSync());
  // Boundary-era servers report the KernelBox MCP client under `execution`, older ones `gpu.available`: one predicate.
  function execAvailable(st) {
    if (!st) return false;
    if (cpuOnly(st)) return false;
    // Your Modal GPU on (kboxlink.js): the person's own KernelBox runs the GPU work, whatever the Included GPU is
    if (window.KboxLink && KboxLink.view && KboxLink.view().on) return true;
    if (st.execution) return !!st.execution.configured;
    return !!(st.gpu && st.gpu.available);
  }
  // One GET per name per dispatch burst (a kernel load asks five times in one tick). The share drops one microtask
  // after dispatch, so a phase-B reload never inherits phase A's GET; each sharer gets its own copy, as modules
  // mutate payloads. Coalescing, never a cache.
  const patchesInflight = new Map();     // name -> this burst's Promise
  const clonePatches = (p) => p == null ? null
    : (typeof structuredClone === "function")
      ? structuredClone(p) : JSON.parse(JSON.stringify(p));
  // Its own fetch: tests/test_patches_fetch_ui.py runs these bare in node. Null on a throw, non-OK status or bad body.
  function fetchPatches(name) {
    // The split-first early view has no patch stack yet (/api/patches 409s and callers re-ask at the verified paint),
    // so answer null without the trip. Guarded by name for node.
    if (typeof AppLive !== "undefined" && AppLive && AppLive.isPreVerify &&
        AppLive.isPreVerify())
      return Promise.resolve(null);
    let inflight = patchesInflight.get(name);
    if (!inflight) {
      inflight = (async () => {
        try {
          const r = await (typeof KNet !== "undefined" && KNet && KNet.profiledFetch ? KNet.profiledFetch : ((typeof BuildProfile !== "undefined" && BuildProfile && BuildProfile.fetch) ? BuildProfile.fetch : fetch))("api/patches?name=" + encodeURIComponent(name),
                                { cache: "no-store" });
          const p = r.ok ? await r.json() : null;
          return (p && p.ok) ? p : null;
        } catch (e) { return null; }
      })();
      patchesInflight.set(name, inflight);
      queueMicrotask(() => {
        if (patchesInflight.get(name) === inflight)
          patchesInflight.delete(name);
      });
    }
    return inflight.then(clonePatches);
  }
  // One patch's mode diff, the narrow read a waiting "computing the diff…" line polls (outputpane_insass.js). Not
  // coalesced: each follow owns its read and aborts it. The reply as sent, so its refusal codes reach the caller.
  async function fetchModeDiff(name, patch, sha, signal) {
    const r = await fetch(`api/patches?name=${encodeURIComponent(name)}&patch=${encodeURIComponent(patch)}` +
                          `&sha=${encodeURIComponent(sha ?? "")}`, { cache: "no-store", signal });
    return r.json();
  }
  // bench_ledger's one door. While a kernel's verify upgrade is outstanding the serve refuses the read
  // (409 upgrade_pending, serve/phased.py), and Chrome logs every 4xx as a console error. So a read asks first: the
  // artifact on screen in its pre-verify view, or a name GET /api/lanes lists in `upgrades_pending` (the serve's
  // marker, the only sign a page reloaded mid-upgrade, or one watching another tab's build, gets), answers
  // {pending: true, name} without the trip, as does a 409 upgrade_pending that raced the check. Pending means "not
  // yet", never an error: once the upgrade lands, `kscope:ledger-ready` {name} tells the readers to read again.
  const LANES_TTL_MS = 1500;
  let lanesRead = null;            // {p, at}: one /api/lanes read shared inside the TTL
  function upgradesPending() {
    if (lanesRead && (lanesRead.at == null || Date.now() - lanesRead.at < LANES_TTL_MS)) return lanesRead.p;
    const rec = { at: null, p: null };
    rec.p = httpJson("api/lanes", { cache: "no-store" }).then((t) => {
      rec.at = Date.now();
      const l = t.ok && t.json ? t.json.upgrades_pending : null;
      return Array.isArray(l) ? l : null;      // null: not known (an older serve, a failed read): ask, and meet the gate
    });
    lanesRead = rec;
    return rec.p;
  }
  function preVerifyOnScreen(name) {
    const L = typeof AppLive !== "undefined" ? AppLive : null;
    if (!L || !L.isPreVerify || !L.isPreVerify() || !L.artifact) return false;
    const a = L.artifact();
    return !!(a && String(a.file || "").replace(/\.json$/, "") === name);
  }
  // true or false, or null when the serve's list is not known (a failed read, a work dir it cannot list)
  async function upgradeOutstanding(name) {
    if (preVerifyOnScreen(name)) return true;
    const l = await upgradesPending();
    return l ? l.includes(name) : null;
  }
  const upgradeWatch = new Map();  // name -> its re-check timer
  // name -> the watch's last interval: a hold that comes straight back (a 409 the lanes read cannot see, from a
  // serve without `upgrades_pending`) waits longer each time instead of asking every second
  const holdMs = new Map();
  function watchUpgrade(name) {
    if (upgradeWatch.has(name) || preview()) return;
    let ms = holdMs.get(name) || 1000;
    const tick = async () => {
      // a visitor's preview upgrades nothing, so nothing is waited for (and its status may say so late)
      if (preview()) { upgradeWatch.delete(name); return; }
      const was = ms;
      ms = Math.min(ms * 1.5, 10000);
      const out = await upgradeOutstanding(name).catch(() => null);
      // not known: wait out the backoff, then let the readers ask (at most one gate refusal every 10 s)
      if (out === true || (out === null && was < 10000)) {
        upgradeWatch.set(name, setTimeout(tick, ms));
        return;
      }
      holdMs.set(name, ms);
      upgradeWatch.delete(name);
      try { document.dispatchEvent(new CustomEvent("kscope:ledger-ready", { detail: { name } })); }
      catch (e) { /* a listener threw: not the watch's business */ }
    };
    upgradeWatch.set(name, setTimeout(tick, ms));
  }
  // The reply is httpPost's, or {pending: true, name, sent: false, ok: false, status: 0, json: null}.
  async function benchLedger(body, extra) {
    const name = body && typeof body.name === "string" && body.name ? body.name : null;
    const pending = () => { watchUpgrade(name); return { pending: true, name, sent: false, ok: false, status: 0,
                                                         parsed: false, json: null, err: null, perr: null, res: null }; };
    if (name && await upgradeOutstanding(name) === true) return pending();
    const t = await httpPost("api/bench_ledger", body, extra);
    if (name && t.status === 409 && t.json && t.json.stage === "upgrade_pending") {
      lanesRead = null;            // the gate knows better than the read before it
      return pending();
    }
    if (name && t.sent) holdMs.delete(name);
    return t;
  }
  // One read per refresh: one build sent `project_load` four times and `project_entries` five, each queued on the
  // serve's per-artifact lane. A share belongs to a generation; a writer that changes the answer ends it with
  // `readChanged(key)`, and `readChanged(key, ev)` bumps once per event so listener B cannot discard A's fresh read.
  // The TTL only backstops outside changes. Every caller gets its own copy.
  const SHARE_TTL_MS = 2500;
  const shares = new Map();        // key -> {p, gen, done}
  const shareGen = new Map();      // key -> generation number
  const shareEvt = new Map();      // key -> the event object that last bumped
  function readChanged(key, ev) {
    if (ev) {
      if (shareEvt.get(key) === ev) return;   // one bump per announcement
      shareEvt.set(key, ev);
    }
    shareGen.set(key, (shareGen.get(key) || 0) + 1);
    shares.delete(key);
  }
  function cloneRead(v) {
    if (v == null || typeof v !== "object") return v;
    try {
      return (typeof structuredClone === "function")
        ? structuredClone(v) : JSON.parse(JSON.stringify(v));
    } catch (e) {
      // not deep-copyable: copy the JSON body, the only part a caller mutates
      return Object.assign({}, v, (v.json && typeof v.json === "object")
        ? { json: JSON.parse(JSON.stringify(v.json)) } : {});
    }
  }
  // `opts.copy: false`: the sharers get the one reply, for a reader that owns what it keeps (the 7 MB version
  // catalog took ~100 ms per copy, once per page open and once per build).
  function sharedRead(key, fn, opts) {
    const copy = !(opts && opts.copy === false) ? cloneRead : (v) => v;
    const gen = shareGen.get(key) || 0;
    const s = shares.get(key);
    // in flight -> always join; settled -> only inside the TTL
    if (s && s.gen === gen &&
        (s.done == null || (Date.now() - s.done) < SHARE_TTL_MS))
      return s.p.then(copy);
    const rec = { gen, done: null, p: null };
    rec.p = Promise.resolve().then(fn).then((v) => {
      rec.done = Date.now();
      return v;
    }, (e) => {
      if (shares.get(key) === rec) shares.delete(key);  // never share a failure
      throw e;
    });
    shares.set(key, rec);
    return rec.p.then(copy);
  }
  // A shared POST's record: a Response cannot be copied and no sharer reads one.
  function readRecord(t) {
    return { sent: t.sent, ok: t.ok, status: t.status, parsed: t.parsed,
             json: t.json, err: t.err, perr: t.perr, res: null };
  }
  function sharedPost(key, url, body, extra) {
    return sharedRead(key, () => httpPost(url, body, extra).then(readRecord));
  }
  // Inline <style>, not an async <link>, so menu and panel geometry apply on first open.
  function injectCss(id, cssText) {
    if (document.getElementById(id)) return;
    const s = document.createElement("style");
    s.id = id;
    s.textContent = cssText;
    document.head.appendChild(s);
  }
  // Run cb once, the first time el is shown, so a hidden-by-default pane fetches nothing at page load.
  function onFirstReveal(el, cb) {
    if (!el) return;
    const shown = () => el.style.display !== "none";
    const fire = () => { try { cb(); } catch (e) {} };
    if (shown()) { fire(); return; }
    const mo = new MutationObserver(() => {
      if (shown()) { mo.disconnect(); fire(); }
    });
    mo.observe(el, { attributes: true, attributeFilter: ["style"] });
  }
  // Run fn now when el is on screen, else once el is shown again: a paint into a hidden tab or pane waits for the
  // reveal (the Warp timeline form in the hidden ktime tab was rebuilt ~15 times per page open, and the hidden
  // Bindings pane held 13,000 of a megakernel page's 24,000 elements). Hidden is display:none or [hidden] set inline
  // on el or an ancestor, the way panes and tabs hide, so the check forces no layout. The reveal's observer runs
  // before the next frame, so the stale content never shows. One wait per key, and the newest fn wins. fn(late): late
  // is true when it runs at the reveal, after the rest of the page painted. Returns true when fn ran now.
  const shownWaits = new Map();        // key -> {fn, el, mo}
  function hiddenOn(el) {
    for (let e = el; e && e.nodeType === 1; e = e.parentElement)
      if (e.hidden || (e.style && e.style.display === "none")) return true;
    return false;
  }
  function paintWhenShown(key, el, fn) {
    const w = shownWaits.get(key);
    if (w) { w.mo.disconnect(); shownWaits.delete(key); }
    if (!el || !el.isConnected || typeof MutationObserver !== "function" || !hiddenOn(el)) { fn(false); return true; }
    const rec = { fn, el, mo: null };
    rec.mo = new MutationObserver(() => {
      if (hiddenOn(el)) return;
      rec.mo.disconnect();
      if (shownWaits.get(key) !== rec) return;     // superseded, or flushed already
      shownWaits.delete(key);
      rec.fn(true);
    });
    // any ancestor's reveal may be the one that shows it
    for (let e = el; e && e.nodeType === 1; e = e.parentElement)
      rec.mo.observe(e, { attributes: true, attributeFilter: ["style", "hidden"] });
    shownWaits.set(key, rec);
    return false;
  }
  // Run now every wait whose element shows: a tab or pane that reveals itself calls it before it announces the
  // reveal, so its listeners find the content painted, as before (the observer runs only after them).
  function flushShown() {
    for (const [key, w] of [...shownWaits]) {
      if (shownWaits.get(key) !== w || hiddenOn(w.el)) continue;     // an earlier fn may have re-armed it
      w.mo.disconnect();
      shownWaits.delete(key);
      w.fn(true);
    }
  }
  function ensureEl(id, hostSel, tag) {
    let el = document.getElementById(id);
    if (!el) {
      const host = document.querySelector(hostSel);
      if (!host) return null;
      el = document.createElement(tag || "div");
      el.id = id;
      host.appendChild(el);
    }
    return el;
  }

  // The writer of a pane note owns its lifetime, including whether a repaint is still the same occurrence.
  const DISMISS = '<button type="button" class="pane-dismiss" title="Dismiss" aria-label="Dismiss"></button>';
  function addDismiss(host, dismiss) {
    host.insertAdjacentHTML("beforeend", DISMISS);
    const button = host.lastElementChild;
    button.onclick = () => {
      const pane = host.closest(".pane");
      if (pane && document.activeElement === button) window.KFocus?.rest(pane);
      dismiss();
    };
    return button;
  }

  // Execution passes the same occurrence for every paint of a note, including updates to an inline report.
  const dismissed = new WeakMap();
  function noteHtml(occurrence, key, html) {
    if (!html || dismissed.get(occurrence)?.has(key)) return "";
    return `<div class="pane-note" data-note="${key}">${html}${DISMISS}</div>`;
  }
  function dismissNote(occurrence, host) {
    if (!occurrence) return;
    if (!dismissed.has(occurrence)) dismissed.set(occurrence, new Set());
    dismissed.get(occurrence).add(host.dataset.note);
    const pane = host.closest(".pane");
    if (pane && host.contains(document.activeElement)) window.KFocus?.rest(pane);
    host.remove();
  }

  window.PanesBase = { bind, esc, hex, LS, lsGet, lsSet, lsDel, httpJson, httpPost, op, latest, withCancelId,
      cancelledReply, retryAfterMs, tooFast, pressWatch, statusSync, statusRecheckPending, overCap, onStatus, allowRun, preview, probeStatus, refreshStatus, overlayStatus, execAvailable, cpuOnly, cpuOnlyNow, fetchPatches,
      fetchModeDiff, readChanged, sharedRead, sharedPost, benchLedger, injectCss, onFirstReveal, paintWhenShown, flushShown,
      ensureEl, addDismiss, noteHtml, dismissNote };
})();
