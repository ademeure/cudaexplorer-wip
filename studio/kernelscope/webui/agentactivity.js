"use strict";
// agentactivity.js — window.KAgentActivity: what your agents are doing on this serve, shown on your page as it
// happens (docs/WEBUI_MAP.md "Your agents' activity"). It asks GET /api/activity (serve/activity.py) about once a
// second while the page is visible, and never holds a request open: a page that always had one in flight would never
// read as idle to a browser driver (Playwright's networkidle), which tests and agents wait on. The serve keeps only
// work a browser did not send, and shows a reader only its own person's (an agent counts for its listed owner), so
// all of it is someone other than this page:
//   * an agent's running build, run or capture is a quiet entry in the busy chip (busy.js): "codex is running Warp
//     timeline on softmax_rows · 3.0 s". It never leads over your own op, never counts in its "+N", and the chip's
//     stop never reaches it. It shows in the chip alone: the top bar and the tab title stay the person's own;
//   * a new version id for the kernel on screen reads the catalog again (app.js refreshIndex), so the state bar's
//     newer-version dot shows; a landed run reads the Output pane's stored runs and History again; a kernel an
//     agent made reads the catalog once, so the picker lists it.
(function () {
  // the wait after each reply, timed from the reply so a slow serve still leaves the page a quiet second
  const GAP_MS = 1000;
  // latest: the serve's newest ids per kernel in the last reply; base: the first reply's, only for run counts (a
  // version's baseline is the page's own catalog, never the feed); acted: per kernel, the ids this page last acted
  // on; names: the new kernels the page already read the catalog for
  const S = { state: "idle", seq: null, latest: null, base: null, acted: Object.create(null), names: new Set(),
              errors: 0, shown: new Set(), heard: null, backs: 0 };
  const POLL = Panes.latest();     // the latest poll loop wins: a stop or a new loop aborts the one before
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  // "codex is running Warp timeline on softmax_rows": the verb's own label (launchrules.js), never a tool name; a
  // caller with no agent name of its own is "an agent"
  function lineOf(e) {
    const a = String(e.actor || "");
    const who = a.startsWith("agent:") ? a.slice(6) : "an agent";
    const name = e.name || "a kernel";
    if (e.build) return `${who} is building ${name}`;
    if (!e.verb) return `${who} is working on ${name}`;
    if (e.verb === "run") return `${who} is running ${name}`;
    if (e.verb === "time") return `${who} is timing ${name}`;
    // launchrules.js declares a top-level const, so it is a global name but not a window property
    const V = typeof LaunchRules !== "undefined" && LaunchRules.VERBS ? LaunchRules.VERBS : {};
    const label = (V[e.verb] && V[e.verb].label) || String(e.verb).replace(/_/g, " ");
    return `${who} is running ${label} on ${name}`;
  }

  // The serve's list of what runs now, as quiet busy-chip entries: each new one begins before a gone one ends, so
  // back-to-back ops never blink. `now` is the serve's clock, so a page that opens late shows the right age.
  function showRunning(list, now) {
    const B = window.KBusy;
    if (!B || !B.sync) return;
    const next = new Set();
    for (const e of Array.isArray(list) ? list : []) {
      if (!e || typeof e.key !== "number") continue;
      const key = "agent:" + e.key;
      next.add(key);
      const line = lineOf(e);
      const t0 = performance.now() - Math.max(0, (Number(now) || e.t) - e.t) * 1000;
      // quiet: never leads over the person's own op or counts in its "+N"; chipOnly: no top bar, no tab title
      B.sync(key, S.shown.has(key) ? { op: line, title: line }
                                    : { op: line, title: line, t0, quiet: true, chipOnly: true });
    }
    S.shown.forEach((key) => { if (!next.has(key)) B.end(key); });
    S.shown = next;
  }

  // What changed since the page last acted: a kernel its picker does not list (an agent's new kernel: the picker
  // reads the catalog once), and for the kernel on screen a version (the dot) or a landed run (Output, History).
  // The baseline is what the page itself loaded, not the feed's first reply: a tab shown only after an agent built
  // a version or a kernel still hears of it. News that lands before the page has a subject waits for it
  // (kscope:subject asks again).
  async function onLatest() {
    if (!S.latest) return;
    const A = window.AppLive || {};
    const cur = window.KSubject && KSubject.current ? KSubject.current() : null;
    const name = cur && cur.file ? String(cur.file).replace(/\.json$/, "") : null;
    // a kernel is new when the serve names a version of it (a run alone names a kernel that was there) and the
    // page's catalog (app.js hasKernel) does not list it; until the page's own first read (app_nav.js LAST_INDEX,
    // a top-level let, so a global name but not a window property) there is no list to miss it
    const read = typeof LAST_INDEX !== "undefined" && !!LAST_INDEX;
    const fresh = !read || !A.hasKernel ? [] : Object.keys(S.latest).filter((n) =>
      (S.latest[n] || {}).version_id && !S.names.has(n) && !A.hasKernel(n + ".json"));
    fresh.forEach((n) => S.names.add(n));
    let version = false, run = false;
    if (name) {
      const was = name in S.acted ? S.acted[name] : null, now = S.latest[name] || {};
      S.acted[name] = now;
      // first look at this kernel: news unless the page's catalog already holds that version (then newerState has
      // already weighed it)
      const known = (v) => !!(A.versionById && A.versionById(v));
      version = !!now.version_id && (was ? now.version_id !== was.version_id : !known(now.version_id));
      run = (now.runs || 0) > ((was || S.base[name] || {}).runs || 0);
    }
    if (version || run) {
      if (window.KReadShare && KReadShare.stale) KReadShare.stale("activity");
      if (run && window.OutputPane && OutputPane.refreshStored) OutputPane.refreshStored();
      if (window.HistoryPane && HistoryPane.news) HistoryPane.news();
    }
    // the catalog read repaints the state bar (app_traces.js loadVindex), so the dot shows
    if ((version || fresh.length) && window.AppLive && AppLive.refreshIndex) await AppLive.refreshIndex();
  }
  document.addEventListener("kscope:subject", (e) => {
    if (e && e.detail && e.detail.phase === "prepare") return;
    onLatest().catch((err) => console.error("agent activity", err));
  });

  async function loop() {
    const poll = POLL.begin();
    S.state = "on";
    while (poll.live()) {
      const q = S.seq == null ? "" : "?since=" + encodeURIComponent(S.seq);
      let j = null, status = 0;
      try {
        const r = await fetch("api/activity" + q, { cache: "no-store", signal: poll.signal });
        status = r.status;
        if (r.ok) j = await r.json();
      } catch (err) {
        if (!poll.live()) return;
      }
      if (!poll.live()) return;
      // a release's countdown rides this poll (releasenotice.js); while one is announced or under way, a refusal
      // may be the restarting serve's, so it is asked again soon rather than taken as "no feed here"
      const notice = window.KReleaseNotice;
      if (notice) notice.seen(j);
      const restarting = !!notice && notice.expecting();
      // a serve without the feed, or one that will never show this caller
      // anything (nobody signed in): nothing to follow
      if ((!restarting && status >= 400 && status < 500 && status !== 408 && status !== 429)
          || (j && j.for_you === false)) {
        S.state = "unavailable"; showRunning([], 0); return;
      }
      if (!j || j.ok !== true || typeof j.seq !== "number") {
        S.errors++;
        await sleep((restarting && notice.retryMs()) || Math.min(30000, 1000 * 2 ** Math.min(S.errors, 5)));
        continue;
      }
      S.errors = 0;
      // A serve that came back holds none of the page's in-memory state, so the page counts each return for the
      // pair folder's settings report (pairloop.js reportSettings): a serve's answer after the people front's resting
      // one (the person's serve had stopped), or with another life token than the last (a restart).
      const boot = typeof j.boot === "string" ? j.boot : null;
      if (!j.resting && S.heard && (S.heard.resting || (boot && S.heard.boot && boot !== S.heard.boot))) S.backs++;
      S.heard = { resting: !!j.resting, boot };
      S.seq = j.seq;
      showRunning(j.running, j.now);
      S.latest = j.latest && typeof j.latest === "object" ? j.latest : {};
      if (!S.base) S.base = S.latest;
      try { await onLatest(); } catch (err) { console.error("agent activity", err); }
      await sleep(GAP_MS);
    }
  }
  const stop = () => POLL.cancel();
  // Only on a live serve, by the page's one status probe (panes_base.js probeStatus). A probe that found no serve is asked again when the page reads the status again
  // (kscope:status). Only while the page is visible: a hidden tab holds no poll open, and catches up when it shows.
  async function sync() {
    if (S.state === "unavailable") return;
    if (document.visibilityState === "hidden") { stop(); S.state = "hidden"; return; }
    if (!(await Promise.resolve().then(() => Panes.probeStatus()).catch(() => null))) return;
    // a visitor's preview has no agents of its own, and its open tab asks nothing while it sits (preview.js)
    if (Panes.preview()) { S.state = "unavailable"; return; }
    if (S.state !== "on" && document.visibilityState !== "hidden") loop();
  }
  document.addEventListener("visibilitychange", sync);
  document.addEventListener("kscope:status", sync);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", sync, { once: true });
  else setTimeout(sync, 0);

  window.KAgentActivity = { state: () => S.state, cursor: () => S.seq, line: lineOf, backs: () => S.backs };
})();
