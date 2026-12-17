"use strict";
// splitrefine.js — window.KSplitRefine: follows the background refine of the split on screen (docs/WEBUI_MAP.md
// "Split refine"). A verified build whose split search kept statements whole ("refining") or published the source
// unsplit ("searching") leaves the serve looking for a finer split in the background (serve/split_refine.py). While
// such a build of a kernel is on screen, this asks POST /api/split_refine {name} every 5 s, for at most 30 minutes,
// and stops once the kernel on screen changes or the refine ends. When it says "ready", a clean editor builds again
// through the Build button's own path, so the finer split is proven and published like any build. An unsaved edit is
// never built behind the person's back: the build status line says the finer split waits for a build instead.
(function () {
  const EVERY_MS = 5000;
  const FOR_MS = 30 * 60 * 1000;
  // "none": the build started no refine (a replay, verify off, a limit of 0), so there is nothing to follow
  const ENDED = new Set(["ready", "exact", "stopped", "failed", "none"]);
  // A refine that kept saying "ready" while its rebuilds came out no finer would rebuild forever: a few per kernel
  // per page is plenty, since each rebuild proves what the refine found.
  const MAX_BUILDS = 3;
  const NOTE = "A finer split is ready; build to apply it.";
  const S = { file: null, timer: null, until: 0, builds: Object.create(null), last: null, search: null };
  const FOLLOW = Panes.latest();   // the latest follow wins: a stop aborts the read in flight
  const nameOf = (file) => String(file || "").replace(/\.json$/, "");

  function stop() {
    FOLLOW.cancel();
    if (S.timer) clearTimeout(S.timer);
    S.timer = null;
    S.file = null;
  }

  // The kernel the page shows now, when the page can say: the subject's file, else the one this follows.
  function shownFile() {
    const cur = window.KSubject && KSubject.current ? KSubject.current() : null;
    return cur && cur.file ? cur.file : S.file;
  }

  // One plain line under the build status strip (#edStatusBody), replaced by the next build's own status.
  function note(text) {
    const host = document.getElementById("edStatusBody") || document.getElementById("edStatus");
    if (!host) return;
    const old = host.querySelector && host.querySelector(".ed-refine-note");
    if (old) old.remove();
    const div = document.createElement("div");
    div.className = "ed-refine-note lpinfo";
    div.textContent = text;
    host.appendChild(div);
  }

  // The same build the Build button starts (srcide.js pressBuild): the button itself when it is on screen, else the
  // engine's build. Only for the kernel on screen, a clean editor and no build already going.
  function rebuild(file) {
    const L = window.LiveEdit;
    const sub = L && L.subject ? L.subject() : null;
    const clean = !!L && L.recompile && (!L.editable || L.editable()) && !(L.isDirty && L.isDirty()) &&
      !(L.isBusy && L.isBusy()) && (!sub || !sub.file || sub.file === file);
    const name = nameOf(file);
    if (!clean || (S.builds[name] || 0) >= MAX_BUILDS) { note(NOTE); return false; }
    S.builds[name] = (S.builds[name] || 0) + 1;
    const go = document.getElementById("edGo");
    if (go && !go.disabled && go.offsetParent !== null) go.click();
    else L.recompile();
    return true;
  }

  async function tick(ask, file) {
    S.timer = null;
    if (!ask.live()) return;
    if (shownFile() !== file || Date.now() > S.until) { stop(); return; }
    const r = await Panes.op("split_refine", { name: nameOf(file) }, { signal: ask.signal });   // never throws
    if (!ask.live()) return;
    // a refusal (an unknown kernel, an older serve) or a failed read has nothing to follow
    if (!r || r.ok !== true) { stop(); return; }
    // the build status chip's hover says how the search goes (app_load.js splitSearchWhy)
    S.last = { file, r };
    if (typeof window.repaintBuildStatus === "function") window.repaintBuildStatus(file);
    if (ENDED.has(r.state)) {
      stop();
      if (r.state === "ready" && shownFile() === file) rebuild(file);
      return;
    }
    S.timer = setTimeout(() => tick(ask, file), EVERY_MS);
  }

  // app_load.js paintEquiv: a verified artifact is on screen for `file`.
  function seen(data, file) {
    const state = data && data.split_search && typeof data.split_search === "object" ? data.split_search.state : null;
    const look = typeof LOOK !== "undefined" && LOOK;
    // a reading belongs to the build it was taken for: another build on screen, even of this kernel, drops it
    if (data && S.search !== data.split_search) { S.search = data.split_search; S.last = null; }
    if (look || !file || (state !== "refining" && state !== "searching") || Panes.preview()) {
      // another kernel, a look at an old version, a build with nothing left to find, or a visitor's preview, which
      // follows nothing, and keeps no reading for the build status hover to show
      if (S.file !== null) stop();
      S.last = null;
      return;
    }
    if (S.file === file && S.timer) return;      // already following this kernel's refine
    stop();
    S.file = file;
    S.until = Date.now() + FOR_MS;
    const ask = FOLLOW.now();       // stop() just began it
    S.timer = setTimeout(() => tick(ask, file), EVERY_MS);
  }

  // The last reading of `file`'s background search for the build whose split_search is `search`, or null.
  const last = (file, search) => (S.last && S.last.file === file && S.search === search ? S.last.r : null);
  window.KSplitRefine = { seen, stop, following: () => S.file, last };
})();
