"use strict";
// window.KSubject: the one thing the page is about, as {project, target, kernel, version} (any may be null) plus look,
// a frozen version shown read-only (docs/ux/HISTORY_STATE_CONTRACTS.md §2.1: #s=<v_…> is look mode). version is only
// what the catalog asserts, never guessed. One publisher (app.js announceSubject) resolves the coordinates against
// /api/subjects (a failed read falls open to scratch), reflects them in the hash and dispatches one kscope:subject event.
// Bounds: one subject object, replaced never mutated; zero listeners installed here; the URL written only through the
// History API (so no hashchange loop); exactly one navigation resolver (app.js), a second refused loudly. The pure half
// exports through CJS for node tests.

(function () {
  // ------------------------------------------------------------ pure half

  const PARAMS = ["p", "t", "k", "v", "s", "pane"];

  // #kernel=<file
  // name
  // source_sha16> is the older deep-link form, kept as an alias. #share=<id> is a share link (share.js), which shows
  // in place of the subject and is never written back.
  function parseHash(hash) {
    const q = new URLSearchParams(String(hash || "").replace(/^#/, ""));
    const out = {};
    PARAMS.forEach((k) => { out[k] = q.get(k) || null; });
    out.kernel = q.get("kernel") || null;
    out.share = q.get("share") || null;
    return out;
  }

  // "" with no subject: the caller must not rewrite the URL to an empty fragment. k is left out when it names
  // `defaultFunc`, the function the target opens on without one (app_load.js defaultFunc), so a plain link stays
  // short; a link that names it anyway still opens it.
  function formatHash(c, pane, defaultFunc) {
    const parts = [];
    const put = (key, v) => {
      if (v != null && v !== "") parts.push(key + "=" + encodeURIComponent(v));
    };
    put("p", c && c.project);
    put("t", c && c.target);
    if (!(c && defaultFunc && c.kernel === defaultFunc)) put("k", c && c.kernel);
    // Look mode leaves v out, so a look link reads as one coordinate.
    if (c && c.look) put("s", c.look);
    else put("v", c && c.version);
    put("pane", pane);
    return parts.length ? "#" + parts.join("&") : "";
  }

  // A project target claims its artifact by artifact_name; everything else (all of it, with no subjects read) is scratch.
  function resolveCoords(subjects, file, func) {
    const name = file ? String(file).replace(/\.json$/, "") : null;
    const kernel = func || null;
    if (!name) return { project: null, target: null, kernel, version: null };
    const projects = (subjects && subjects.projects) || [];
    for (let i = 0; i < projects.length; i++) {
      const ts = projects[i].targets || [];
      for (let j = 0; j < ts.length; j++) {
        if (ts[j].artifact_name === name)
          return { project: projects[i].id, target: ts[j].id, kernel,
                   version: ts[j].version_id || null };
      }
    }
    const row = ((subjects && subjects.scratch) || []).find(
      (k) => k && k.file === name + ".json");
    return { project: "scratch", target: name, kernel,
             version: (row && row.version_id) || null };
  }

  // subjects_payload() synthesizes artifact_name for every target, so the name alone is no evidence. A stale target still loads.
  function targetLoadable(t) {
    return !!(t && t.artifact_name && (t.status !== "unbuilt" || t.workspace));
  }

  const _reEsc = (s) => String(s).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

  // -> {file, status: "ok"
  // "not-found"
  // "unbuilt"
  // "none"}. A project with no target picks its first loadable one; scratch the
  // first unclaimed row. "scratch" is reserved. An unknown project (no subjects read too) falls back to the artifact naming
  // rule <pid>__<tid>_<sha8>: exactly one match resolves. Unknown ids are "not-found", never a silent fallback, and a
  // target that exists but has no build yet is "unbuilt", so the page never calls it deleted.
  function fileForCoords(subjects, index, p, t) {
    if (!p && !t) return { file: null, status: "none" };
    const projects = (subjects && subjects.projects) || [];
    const rows = (index && index.kernels) || [];
    // Case-insensitive, like the serve's.
    if (p && p.toLowerCase() !== "scratch") {
      const proj = projects.find((x) => x.id === p);
      if (proj) {
        const named = (proj.targets || []).filter((x) => !t || x.id === t);
        const hit = named.find(targetLoadable);
        return hit ? { file: hit.artifact_name + ".json", status: "ok" }
                   : { file: null, status: named.length ? "unbuilt" : "not-found" };
      }
      const re = t
        ? new RegExp("^" + _reEsc(p) + "__" + _reEsc(t) +
                     "_[0-9a-f]{8}\\.json$")
        : new RegExp("^" + _reEsc(p) + "__.+_[0-9a-f]{8}\\.json$");
      const hits = rows.filter((k) => k && re.test(String(k.file || "")));
      return hits.length === 1
        ? { file: hits[0].file, status: "ok" }
        : { file: null, status: "not-found" };
    }
    // the synthetic scratch project: everything no project claims
    if (!t) {
      const claimed = new Set();
      projects.forEach((x) => (x.targets || []).forEach((y) => {
        if (y.artifact_name) claimed.add(y.artifact_name + ".json");
      }));
      const first = rows.find((k) => k && k.file && !claimed.has(k.file));
      return first ? { file: first.file, status: "ok" }
                   : { file: null, status: "not-found" };
    }
    // Each form runs over the whole catalog first, so foo.json never shadows foo.json.json's stem by row order.
    const hit = rows.find((k) => k && k.file === t + ".json")
      || rows.find((k) => k && k.file === t)
      || rows.find((k) => k && k.kernel === t);
    return hit ? { file: hit.file, status: "ok" }
               : { file: null, status: "not-found" };
  }

  // A kernel's reference twin is `<kernel>__ref`, the one rule the serve keeps too (its is_twin, kernel_of and
  // twin_name). `name` may end in .json.
  const TWIN_SUFFIX = "__ref";
  const stemOf = (name) => String(name == null ? "" : name).replace(/\.json$/, "");
  const isTwin = (name) => { const s = stemOf(name); return s.endsWith(TWIN_SUFFIX) && s.length > TWIN_SUFFIX.length; };
  const kernelOf = (name) => (isTwin(name) ? stemOf(name).slice(0, -TWIN_SUFFIX.length) : stemOf(name));
  const twinName = (name) => String(name) + TWIN_SUFFIX;

  // What a person reads for a project id. The synthetic project of every kernel no project claims keeps its stored id
  // "scratch" (in links, folders and the serve's API) and reads "default project" on the page.
  const SCRATCH = "scratch", DEFAULT_PROJECT = "default project";
  const projectName = (id) => (id != null && String(id).toLowerCase() === SCRATCH ? DEFAULT_PROJECT : id);

  const API = { parseHash, formatHash, resolveCoords, fileForCoords,
                targetLoadable, isTwin, kernelOf, twinName, projectName, DEFAULT_PROJECT };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof document === "undefined" || typeof window === "undefined")
    return;                        // node lift-and-run: the pure half only

  // ------------------------------------------------------------- DOM half

  let SUBJECTS = null;             // the /api/subjects payload app.js fetched
  let NAV = null;                  // the ONE navigation resolver (app.js)
  let NAVIGATION = null;           // one owner, captured when a navigation starts, never by its completion
  let CUR = { project: null, target: null, kernel: null, version: null,
              look: null, file: null, func: null };

  /** app.js hands over its /api/subjects payload, or null when the read failed. */
  function adopt(payload) { SUBJECTS = payload || null; }

  /** The current subject, as the event detail: a fresh copy every call. */
  function current() { return Object.assign({}, CUR); }

  function acceptHash(hash, preserve, transfer) {
    // Only the resolver can hand a still-pending same-file transfer to an accepted newer function intent.
    // A completion never claims ownership for itself.
    if (!transfer || transfer !== NAVIGATION) NAVIGATION = {};
    NAVIGATION.hash = hash;
    NAVIGATION.reflect = !preserve;
    return NAVIGATION;
  }

  // A pane is independent of the subject. Decode coordinates so parameter order and equivalent escapes do not
  // cancel a transfer. Reading location here also sees fragment edits whose hashchange task has not run yet.
  function ownsNavigation(owner) {
    if (!owner || owner !== NAVIGATION) return false;
    const before = parseHash(owner.hash), now = parseHash(location.hash);
    return PARAMS.filter(k => k !== "pane").concat("kernel", "share").every(k => before[k] === now[k]);
  }

  // No kernel (docs/CHROME.md "Empty serve"): every pane reads one answer: none(), the ks-nokernel body class and the kscope:nokernel event.
  let NONE = false;
  function setNone(on) {
    on = !!on;
    if (on === NONE) return NONE;
    NONE = on;
    if (document.body) document.body.classList.toggle("ks-nokernel", on);
    try {
      document.dispatchEvent(new CustomEvent("kscope:nokernel", { detail: { none: on } }));
    } catch (e) { /* a listener threw; not this module's business */ }
    return NONE;
  }

  // "prepare": the document changed but nothing is rendered; render-coupled panes adopt the artifact. "ready" is the
  // settled subject and alone owns CUR and the URL.
  function publish(ref) {
    if (!ownsNavigation(NAVIGATION)) return current();
    const file = (ref && ref.file) || null;
    const func = (ref && ref.func) || null;
    const phase = (ref && ref.phase) === "prepare" ? "prepare" : "ready";
    // In look mode the frozen version is the subject's version.
    const look = (file && ref && ref.look) || null;
    if (file) setNone(false);        // a document is on screen: there IS a kernel
    const c = resolveCoords(SUBJECTS, file, func);
    if (look) c.version = look;
    const detail = { project: c.project, target: c.target, kernel: c.kernel,
                     version: c.version, look, file, func, phase };
    if (phase === "ready") {
      CUR = { project: c.project, target: c.target, kernel: c.kernel,
              version: c.version, look, file, func };
      try {
        // An explicit #pane= the user navigated with survives.
        const pane = parseHash(location.hash).pane;
        const want = formatHash(CUR, pane, (ref && ref.defaultFunc) || null);
        // A fragment edit queues hashchange as a task. An older load can finish in microtasks before that task;
        // it must leave the new intent intact for the resolver, including a link that cannot resolve.
        if (want && NAVIGATION.reflect) {
          if (location.hash !== want) history.replaceState(null, "", want);
          NAVIGATION.hash = location.hash;
        }
      } catch (e) { /* sandboxed embed: the event still fires */ }
    }
    try {
      document.dispatchEvent(new CustomEvent("kscope:subject", { detail }));
    } catch (e) { /* a listener threw; the publisher is not its business */ }
    return current();
  }

  // A new history entry before the funnel loads a look change, so Back returns to where the reader was. Leaving look
  // writes no v=. replace (Work from here) replaces the entry: a state you now work on is not one Back away.
  function pushLook(file, func, look, replace) {
    try {
      const c = resolveCoords(SUBJECTS, file, func);
      c.look = look || null;
      if (!look) c.version = null;
      const want = formatHash(c, parseHash(location.hash).pane);
      if (want && location.hash !== want)
        history[replace ? "replaceState" : "pushState"](null, "", want);
      if (NAVIGATION) NAVIGATION.hash = location.hash;
    } catch (e) { /* sandboxed embed: the navigation still happens */ }
  }

  // The breadcrumb and the hash restore hand coordinates here. false when nothing could navigate.
  function navigate(coords) {
    return NAV ? NAV(coords || {}) === true : false;
  }
  function onNavigate(cb) {
    if (NAV) throw new Error("KSubject.onNavigate: a resolver is already " +
      "registered — there is exactly one navigation owner");
    NAV = cb;
  }

  window.KSubject = Object.assign(API, {
    adopt, current, publish, navigate, onNavigate, setNone, pushLook, acceptHash,
    navigation: () => NAVIGATION, ownsNavigation,
    none: () => NONE,
    // the looked version id while the page is in look mode, else null
    looking: () => CUR.look || null,
    subjects: () => SUBJECTS,
  });
})();
