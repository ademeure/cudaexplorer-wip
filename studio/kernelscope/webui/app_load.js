"use strict";
// Loading an artifact: the look-mode write net, sections, the mega guard, loadKernel, selectFunc, file tabs.

// The no-write net under the panes' own look-mode refusals: while a frozen version is on screen, a working-copy
// write gets a 409 `look_read_only` here and never reaches the serve. Pure, so the node tests run it.
const LOOK_WRITE_ALWAYS = new Set(["recompile", "sassrun", "profile",
  "ktime", "sass_trace", "trace", "inline_sass", "project_build", "plan_header_clone",
  "ktime_marks",
  // CompileIQ Apply imports a tuned cubin as a new version, and the order/register optimizer applies a patch.
  "compileiq_apply", "kbox_reschedule",
  // Work from here's own writes (and a reset's) pass only with its one-use pass (lookPassed)
  "checkout", "reset", "checkout_repair", "draft_save", "draft_drop"]);
// Measure this state (lookmeasure.js, serve/look_measure.py): a run, timeline, trace or profile naming the looked
// state's `version_id` dispatches its frozen build (a CUDA trace compiles its frozen source) and writes nothing;
// only that passes.
const LOOK_MEASURE_OPS = new Set(["sassrun", "ktime", "trace", "sass_trace", "profile"]);
const LOOK_MEASURE_NOT = ["patch_id", "compare", "ref", "ref_launch", "phase_a", "early_run_token"];
function lookWrites(op, body, lookVid) {
  const b = (body && typeof body === "object") ? body : {};
  if (LOOK_MEASURE_OPS.has(op) && typeof lookVid === "string" && lookVid &&
      b.version_id === lookVid && LOOK_MEASURE_NOT.every((k) => b[k] == null || b[k] === false))
    return false;
  if (LOOK_WRITE_ALWAYS.has(op)) return true;
  if (op === "plan" || op === "plan_header") return b.source != null;
  if (op === "plan_convert" || op === "plan_generate") return !!b.write;
  // the Sweep tab's editor: a preview reads, a save writes the plan or the kernel's source and may rebuild
  if (op === "sweep_plan_edit") return b.save === true;
  if (op === "sass_textedit") return !b.dump_only && !b.dry_run;
  if (op === "patch_history") return !["list", "status", "get"].includes(b.op);
  if (op === "ref_set" || op === "launch_spec")
    return Object.keys(b).some((k) => k !== "name" && k !== "function");
  return false;
}
const STEP_NOTED_HEADER = "X-KScope-Step-Noted";
function headerOf(init, name) {
  const h = init && init.headers;
  return !h ? null : (typeof h.get === "function" ? h.get(name) : h[name]);
}
const REF_SET_LOOK_PASS = Math.random().toString(36).slice(2) + Date.now().toString(36);
function lookPassFor(op) {
  return op === "ref_set" ? REF_SET_LOOK_PASS : null;
}
function versionsFor(name) {
  const n = String(name || "").replace(/\.json$/, "");
  if (!n || typeof VINDEX === "undefined" || !VINDEX) return [];
  const file = n + ".json";
  const al = VINDEX.aliases || {};
  const wvid = al[file] || null;
  const cvid = al["current:" + n] || null;
  const curId = (typeof LOOK !== "undefined" && LOOK && LOOK.file === file && LOOK.vid) || cvid || wvid;
  const out = [];
  for (const v of VINDEX.versions || []) {
    if (!v || !v.id) continue;
    const orig = v.resources && v.resources.original_artifact;
    if (orig === file || v.id === wvid || v.id === cvid || v.id === curId) out.push(v);
  }
  return out.slice().reverse();
}
// The one door in the net: a Work from here request carrying the token checkoutState minted, or an explicit ref_set
// in look mode carrying lookPassFor("ref_set").
function lookPassed(op, init) {
  const got = headerOf(init, LOOK_PASS_HEADER);
  if (!got) return false;
  if (DRAFT_OPS.has(op) && got === DRAFT_PASS) return true;
  if (op === "ref_set" && got === REF_SET_LOOK_PASS) return true;
  return !!lookPass && lookPass.ops.has(op) && got === lookPass.token;
}
// The read forms of a step op move nothing (the SASS editor's dump prefetch, a dry run, a patch history listing): the
// undo list and History are not read again for them, which each open and build did once more.
function readOnlyStep(op, init) {
  const text = init && typeof init.body === "string" ? init.body : "";
  // a multi-MB edit is never parsed for this: a read form names itself
  if (op === "sass_textedit" ? !/"(dump_only|dry_run)":\s*true/.test(text)
      : op !== "patch_history" || !/"op":\s*"(list|status|get)"/.test(text)) return false;
  let b = null;
  try { b = JSON.parse(text); } catch (e) { return false; }
  if (!b || typeof b !== "object") return false;
  return op === "sass_textedit" ? (b.dump_only === true || b.dry_run === true)
    : ["list", "status", "get"].includes(b.op);
}
(function lookWriteNet() {
  if (typeof window === "undefined" || typeof window.fetch !== "function") return;
  // the op of a POST /api/<op>, else null
  const postOp = (input, init) => {
    const url = String(typeof input === "string" ? input : (input && input.url) || "");
    const m = /(?:^|\/)api\/([a-z_]+)(?:[?#]|$)/.exec(url);
    const method = String((init && init.method) || (input && input.method) || "GET").toUpperCase();
    return m && method === "POST" ? m[1] : null;
  };
  const handle = (raw, input, init) => {
    if (LOOK) {
      const op = postOp(input, init);
      if (op) {
        let body = null;
        try { body = init && typeof init.body === "string" ? JSON.parse(init.body) : null; }
        catch (e) { body = null; }
        if (lookWrites(op, body, LOOK.vid) && !lookPassed(op, init))
          return Promise.resolve(new Response(JSON.stringify({ ok: false, stage: "look",
            code: "look_read_only", error: "an earlier state is on screen, read-only: " +
              "nothing is written while looking (Back to working, in the state bar)" }),
            { status: 409, headers: { "Content-Type": "application/json" } }));
      }
    }
    const out = raw(input, init);
    // The undo list follows every step: a POST that may move the working copy re-reads it. A caller that parses
    // the reply itself says so (STEP_NOTED_HEADER) and notes the step (noteStep): a build's reply is 20-50 MB on a
    // megakernel, and parsing a clone of it here took as long again.
    try {
      const op = postOp(input, init);
      if (op && UNDO_OPS.has(op) && !headerOf(init, STEP_NOTED_HEADER) && !readOnlyStep(op, init))
        out.then((res) => res && res.ok ? res.clone().json() : null)
          .then((j) => noteStepReply(op, j), () => {});
    } catch (e) {}
    return out;
  };
  if (window.KNet && typeof window.KNet.use === "function") {
    window.KNet.use("app_load", handle);
  } else {
    const raw = window.fetch.bind(window);
    window.fetch = (input, init) => handle(raw, input, init);
  }
  const wireLookHelpers = () => {
    if (typeof window !== "undefined" && window.AppLive && typeof window.AppLive === "object") {
      if (!window.AppLive.lookPassFor) window.AppLive.lookPassFor = lookPassFor;
      if (!window.AppLive.versionsFor) window.AppLive.versionsFor = versionsFor;
    }
  };
  wireLookHelpers();
  if (typeof document !== "undefined" && document.readyState === "loading")
    document.addEventListener("DOMContentLoaded", wireLookHelpers);
})();
// The undo list's note of a step whose reply its caller parsed (lookWriteNet).
function noteStep(op, j) {
  if (UNDO_OPS.has(op)) noteStepReply(op, j);
}
let lookTok = 0;
let lookFetching = false;

// The workspace rules count a kernel a page shows as in use, so its caches, build leftovers and plan inputs never go
// while it is open in a tab someone uses (serve/space_rules.py:note_open). The page says which kernel it shows on each
// load, when the tab is shown again (a switch to it, its window restored, a page back from the browser's cache, a
// frozen tab resumed) and every 5 minutes, which a hidden tab's throttled timers still keep; a failed say is only
// skipped. A tab nobody has used for 2 hours stops saying so until it is used again, and says at once when it is, so a
// forgotten tab keeps its kernel from idling for at most that long. Use is a key, a click or tap, the wheel, the
// pointer moving in the focused window, or a load of another kernel or a show of the tab in sight in the focused
// window. A pointer passing over a window someone works beside is no use, nor a page scrolled under a parked pointer,
// nor a scroll, which the page makes itself, nor a key a keep-awake tool presses, nor the window's focus alone or the
// one pointer move the system makes when another window closes, nor a build's artifact, a reload of the kernel or
// another function or version of it (loadKernel); a tab the browser restores or reloads in the background says
// nothing until someone looks at it. A tab the browser froze or discarded says nothing until
// it is shown again. A show counts only within a day of the last input or load in the tab, since the system can also
// show and focus a forgotten tab with nobody there (a window that covered it closing), so nothing but a person, or
// the page loaded afresh (a browser restoring its tabs), keeps a tab in use for more than a day.
const KERNEL_OPEN_MS = 5 * 60 * 1000;
const KERNEL_OPEN_FOR_MS = 2 * 60 * 60 * 1000;
// Chrome shows a tab switched to, a window restored, a frozen tab resumed or a page back from its cache before it gives
// the page focus: a focus this soon after such a show completes it
const KERNEL_SHOW_FOCUS_MS = 2000;
const KERNEL_SHOW_AFTER_USE_MS = 24 * 60 * 60 * 1000;
// a pointer move counts only this soon after the one before it: a hand makes a run of moves, while a window that
// covered the browser closing makes one, to where the pointer was left in that window
const KERNEL_MOVE_RUN_MS = 1000;
// a click this soon after a held Enter's or Space's repeat is that key's: Enter held on a focused button or link clicks
// it at every repeat; no other key's repeat holds a click back
const KERNEL_HELD_KEY_MS = 1000;
let kernelOpenTimer = null;
let kernelTouchedAt = 0;                                // the last use: an input, a load in sight or a show
let kernelInputAt = 0;                                  // the last input or load, in sight or not, never a build's
function tabInSight() {
  return document.visibilityState === "visible" && document.hasFocus();
}
function sayKernelOpen(loaded) {
  if (loaded === true) {
    // a load behind the current tab (a link opened in a new tab) is no use yet, but a switch to it later counts. A
    // reload of the kernel or a build's own artifact (a build's, an agent's, an import's, a watched file's) never
    // comes here: it says only for a tab still in use, since it comes with nobody there too, and a person who asked
    // for it was seen at their click or key
    kernelInputAt = Date.now();
    if (tabInSight()) kernelTouchedAt = kernelInputAt;
  }
  if (kernelOpenTimer == null) kernelOpenTimer = setInterval(sayKernelOpen, KERNEL_OPEN_MS);
  if (!loadedFile || Date.now() - kernelTouchedAt > KERNEL_OPEN_FOR_MS) return;
  // the reply is read though nothing uses it: unread, this say never counted as finished in Chromium under Playwright,
  // so a harness that waits for every request to finish, or for the network to go idle, waited for it until its
  // deadline (test_edit_reads_ui.py at 180 s for every request, and test_inline_sass_ui_wiring.py's
  // never_posts[unavailable] for the network to go idle)
  fetch("api/kernel_open?file=" + encodeURIComponent(loadedFile), { cache: "no-store" }).then((r) => r.text()).catch(() => {});
}
// What a person does in the page counts from its start, before any kernel loads, so the click that opens a project's
// first build is seen when the build's artifact arrives.
function watchKernelUse() {
  // a context without page events (the web UI's node checks load this file with a bare window) has no use to watch
  if (typeof window === "undefined" || typeof window.addEventListener !== "function") return;
  const used = () => {
    const quiet = Date.now() - kernelTouchedAt > KERNEL_OPEN_FOR_MS;
    kernelTouchedAt = kernelInputAt = Date.now();
    if (quiet) sayKernelOpen();                         // back after the tab went quiet: said now, not at the tick
  };
  const showUsed = () => {
    if (Date.now() - kernelInputAt > KERNEL_SHOW_AFTER_USE_MS) return;
    kernelTouchedAt = Date.now();
    sayKernelOpen();
  };
  for (const ev of ["pointerdown", "wheel", "touchstart"])
    window.addEventListener(ev, used, { capture: true, passive: true });
  // a click with no pointer or key before it is an assistive tool's (a screen reader's or voice control's
  // activation); the page's own scripted clicks are not trusted, and are no use
  let heldKeyAt = -Infinity;
  window.addEventListener("click", (e) => { if (e.isTrusted && Date.now() - heldKeyAt > KERNEL_HELD_KEY_MS) used(); },
                          { capture: true, passive: true });
  // a key keep-awake tools press by default (F13 to F24, a lock key, Shift alone, a volume or media key) is no use,
  // nor a key held down; Control, Alt or Meta alone is use, since a screen reader's commands reach the page as those
  const keepAwakeKeys = /^(F1[3-9]|F2[0-4]|ScrollLock|NumLock|CapsLock|Shift|Audio\w+|Media\w+)$/;
  window.addEventListener("keydown", (e) => {
    if (e.repeat) { if (e.key === "Enter" || e.key === " ") heldKeyAt = Date.now(); }
    else if (!keepAwakeKeys.test(e.key || "")) used();
  }, { capture: true, passive: true });
  let pointerAt = "", pointerMovedAt = -Infinity;
  window.addEventListener("pointermove", (e) => {
    const at = e.screenX + "," + e.screenY;
    if (at === pointerAt) return;                       // a page scrolled under a parked pointer
    const now = Date.now();
    if (now - pointerMovedAt <= KERNEL_MOVE_RUN_MS && document.hasFocus()) used();
    pointerAt = at;
    pointerMovedAt = now;
  }, { capture: true, passive: true });
  let shownAt = -Infinity;
  const shown = () => {
    if (document.visibilityState !== "visible") return;
    if (document.hasFocus()) showUsed();
    else shownAt = Date.now();                          // its focus may come just after (KERNEL_SHOW_FOCUS_MS)
  };
  document.addEventListener("visibilitychange", shown);
  document.addEventListener("resume", shown);
  window.addEventListener("pageshow", (e) => { if (e.persisted) shown(); });
  window.addEventListener("focus", () => {
    if (Date.now() - shownAt <= KERNEL_SHOW_FOCUS_MS && tabInSight()) showUsed();
    shownAt = -Infinity;
  });
}
watchKernelUse();

function showKernelLoadError(file, err) {
  let b = document.getElementById("kernelLoadError");
  if (!b) {
    b = document.createElement("div");
    b.id = "kernelLoadError";
    b.className = "diffbanner bad";
    b.setAttribute("role", "alert");
    _noticeStrip().appendChild(b);
  }
  b.textContent = `could not load ${file}: ${String((err && err.message) || err)}`;
  const mb = document.getElementById("megaBanner");
  if (mb) mb.remove();
}
function clearKernelLoadError() {
  const b = document.getElementById("kernelLoadError");
  if (b) b.remove();
}

// Mega-artifact guard: a 115 MB artifact froze the main thread ~8 s, so nothing over MEGA_LIMIT loads without
// consent. Size: the index row's `bytes`, else the reply's decoded size (an over-limit body is cancelled after
// headers).
const MEGA_LIMIT = window.KS_MEGA_LIMIT || 25 * 1024 * 1024;
const megaConsent = new Set();
// "open one function" answers while that file stays on screen: a reload of it (back from a look at a version, a
// rebuild) opens a slice again instead of asking twice. Opening another file drops it, so a return asks again.
// {file, fn}: the file on screen and the function last opened as a slice of it.
let sliceConsent = null;
let loadAbort = null;

// Section-sliced first paint: above SECTION_LIMIT only the visible panes' sections load (artifact_slice.py
// `sections=`, 24.9 MB became 1.3 MB); the rest travel when their pane opens. Without /api: the whole file.
const SECTION_LIMIT = window.KS_SECTION_LIMIT || 2 * 1024 * 1024;
const GLOBAL_SECTIONS = ["ptx_source"];
// The timeline runs on split_insns and flow, both in firstSections().
const PANE_SECTIONS = { ptxPane: ["ptx_insns", "ptx_source"] };

// plus orig_insns when the plain-lineinfo overlay is the saved mode: it pairs those rows with the split
function firstSections() {
  const s = ["split_insns", "flow", "register_map"];
  if (KSettings.get("src.hoverHighlight") === "plain") s.push("orig_insns");
  return s;
}

function sectionDeferred(name) {
  const s = DATA && (DATA.slice || DATA.partial);
  return !!(s && (s.sections_omitted || []).indexOf(name) >= 0);
}

// Phase A's view of the function on screen alone (`partial`, livebuild.js fast_function): the build's other
// functions and sections come with its whole view, a later write, never from the artifact of record, which is the
// previous build. A pick of another function waits for that view; reloadKernel honours it. fn null is a link
// without #k=: the default function, which only the whole view knows (noteDefaultFunc).
let partialWant = null;          // {file, fn}
// A slice build of this file from its request to its verdict or its end (livebuild.js): a pick of another function
// waits (`want`), since the artifact of record is still the previous build and the build reads nothing else.
// {token, file, want}
let sliceBuilding = null;
// A phase-A slice of the build's view of one function (livebuild.js asPhaseSlice): its other sections come with the
// verdict, as a partial view's do.
const sliceAwaitsVerdict = (d) => !!(d && d.slice && d.slice.awaits_verdict);
let partialSettle = null;        // {promise, resolve}: settled when the view on screen is no longer partial
function partialSettled() {
  if (!(DATA && (DATA.partial || sliceAwaitsVerdict(DATA)))) return Promise.resolve();
  if (!partialSettle) {
    let resolve;
    const promise = new Promise((r) => { resolve = r; });
    partialSettle = { promise, resolve };
  }
  return partialSettle.promise;
}
function settlePartial() {
  if (partialSettle) { partialSettle.resolve(); partialSettle = null; }
}
// The build ended without its whole view (cancelled, or the poll gave up): list what `view` holds, and drop a pick
// it cannot answer. A no-op once another view is on screen.
function partialEnded(view) {
  if (!(DATA && DATA.partial) || (view && DATA !== view)) return;
  // the build's functions stay known to the verify scope (liveedit.js), not to the selector
  DATA.partialFunctions = DATA.partial.functions;
  DATA.partial = null;
  artifactProjection = null;
  partialWant = null;
  settlePartial();
  // NVRTC's preview keeps its mark, now saying that nvcc never checked it (DATA.preview stays, so no verdict adopts it)
  markArtifactPartial(DATA);
  SECTION_REFRESH.latency();
  fillFuncSelect();
}
// The selector lists the artifact's functions (artifactFuncs), the one on screen picked.
function fillFuncSelect() {
  const fsel = $("func"), funcs = artifactFuncs(), lmap = FnNames.labels(funcs);
  fsel.innerHTML = "";
  funcs.forEach((fn) => {
    const o = document.createElement("option");
    o.value = fn;
    o.textContent = lmap.get(fn); o.title = funcTip(fn, lmap.get(fn));
    fsel.appendChild(o);
  });
  if (FUNC) fsel.value = FUNC;
  if (window.FnLens) FnLens.refresh();     // no kscope:subject here: the kernel lenses offer what the picker does
}

// Null when the serve cannot answer. An abort propagates: never fall back to a whole load the user left.
async function fetchSectioned(file, sections, signal) {
  const t = await Panes.httpJson("api/artifact_slice?name=" +
    encodeURIComponent(file) + "&sections=" + sections.join(","),
    { cache: "no-cache", signal });
  // An abort before the request is `err`, one cut mid-body is `perr`; both must re-throw.
  if (!t.sent && t.err && t.err.name === "AbortError") throw t.err;
  if (t.perr && t.perr.name === "AbortError") throw t.perr;
  if (!t.ok) return null;
  const d = t.json;
  return (d && d.functions && d.slice) ? d : null;
}

const sectionInFlight = new Map();

// False when a fetch failed or the artifact moved on: the caller must say so rather than draw an empty pane.
async function ensureSections(names) {
  const want = [...new Set(names.filter(sectionDeferred))];
  if (!want.length) return true;
  const artifact = DATA;
  if (DATA.partial || sliceAwaitsVerdict(DATA)) {
    // the build's whole view brings them: a full load the panes redraw from
    await partialSettled();
    return false;
  }
  const functions = COMPILE_FUNCTIONS;  // replies describe the compiled base
  const fns = Object.keys(functions);
  // a phase-A slice reads its sections from its build's fast file (read_from), never the previous build's artifact;
  // a slice reads the function on screen alone
  const file = (DATA.slice && (DATA.slice.read_from || DATA.slice.artifact_file)) || loadedFile;
  const one = DATA.slice && DATA.slice.function ? "&function=" + encodeURIComponent(DATA.slice.function) : "";
  const fresh = want.filter((n) => !sectionInFlight.has(n));
  if (fresh.length) {
    const p = fetchJsonRetry("api/artifact_slice?name=" +
      encodeURIComponent(file) + one + "&sections=" + fresh.join(","));
    fresh.forEach((n) => sectionInFlight.set(n, p));
  }
  const pending = want.map((n) => [n, sectionInFlight.get(n)]);
  let d = null, err = null;
  try {
    d = await Promise.all([...new Set(pending.map(([, p]) => p))]);
  } catch (e) { err = e; }
  pending.forEach(([n, p]) => {
    if (sectionInFlight.get(n) === p) sectionInFlight.delete(n);
  });
  if (DATA !== artifact) return false;
  if (err || !d) return false;
  const landed = new Set();
  for (const reply of d) {
    if (!reply || !reply.functions) continue;
    // Same build or nothing: merging sections of a rebuilt file would show two programs at once.
    const g = reply.slice && reply.slice.generation;
    if (DATA.slice.generation && g !== DATA.slice.generation) {
      console.warn("kernelscope: " + file + " was rebuilt — its deferred " +
        "sections were not merged into the loaded build");
      continue;
    }
    for (const n of want) {
      if (landed.has(n) || !sectionDeferred(n)) continue;
      if (GLOBAL_SECTIONS.indexOf(n) >= 0) {
        if (n in reply) {
          DATA[n] = reply[n]; artifactProjection = null; landed.add(n);
        }
        continue;
      }
      if (fns.some((fn) => !reply.functions[fn])) continue;
      let any = false;
      for (const fn of fns) {
        const src = reply.functions[fn];
        if (src && n in src) {
          // Replace, never mutate: earlier readers keep the record they held.
          COMPILE_FUNCTIONS = Object.assign({}, COMPILE_FUNCTIONS, {
            [fn]: Object.assign({}, COMPILE_FUNCTIONS[fn], { [n]: src[n] })
          });
          any = true;
        }
      }
      if (any) landed.add(n);
    }
  }
  const om = DATA.slice.sections_omitted || [];
  DATA.slice.sections_omitted = om.filter((n) => !landed.has(n));
  // Both PTX sections share renderPtx, so the Set schedules one paint when they land together.
  const refresh = new Set([...landed].map((n) => SECTION_REFRESH[n]).filter(Boolean));
  if (refresh.has(rerenderCurrentFunction)) {
    refresh.clear(); refresh.add(rerenderCurrentFunction);
  }
  refresh.forEach((update) => {
    // Sections enrich the same binary, so a loaded trace still describes it.
    try { update(update === rerenderCurrentFunction); }
    catch (e) {}
  });
  return want.every((n) => !sectionDeferred(n));
}

// Re-wired on every load: the omitted set belongs to this load.
function wireSectionPanes() {
  Object.keys(PANE_SECTIONS).forEach((id) => {
    const need = PANE_SECTIONS[id].filter(sectionDeferred);
    if (need.length) Panes.onFirstReveal($(id), () => ensureSections(need));
  });
}

const fmtMB = (b) => (b / 1048576).toFixed(1) + " MB";

function megaDeferredError(file, size) {
  const e = new Error(`${file} is ${fmtMB(size)} — not loaded automatically`);
  e.megaDeferred = true;
  e.size = size;
  return e;
}

// One GET, the guard, and for consented big bodies a streamed read so an abort lands between chunks.
async function fetchArtifactGuarded(file, signal) {
  const limit = megaConsent.has(file) ? Infinity : MEGA_LIMIT;
  const known = (KINDEX[file] && KINDEX[file].bytes) || 0;
  if (known > limit) throw megaDeferredError(file, known);
  if (known >= SECTION_LIMIT) {
    const d = await fetchSectioned(file, firstSections(), signal);
    if (d) return d;
  }
  for (let attempt = 0; ; attempt++) {
    try {
      // "no-cache", not "no-store": the server ETags data/*.json, so a 304 costs no transfer.
      const r = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)("data/" + file, { cache: "no-cache", signal });
      if (!r.ok) {
        const error = new Error("HTTP " + r.status);
        error.status = r.status;
        error.res = r;
        throw error;
      }
      // Content-Length measures decoded bytes only when the body is not encoded. X-JSON-Bytes names the decoded
      // size of every data file, but for one stored gzip-encoded (a version's artifact) it is the file's own claim,
      // so it may refuse a load early and never vouches for one under the limit.
      const enc = (r.headers.get("content-encoding") || "").toLowerCase();
      const exact = (!enc || enc === "identity") ? Number(r.headers.get("content-length")) || 0 : 0;
      const len = Number(r.headers.get("x-json-bytes")) || exact;
      if (len > limit) {
        try { if (r.body) r.body.cancel(); } catch (e) {}
        throw megaDeferredError(file, len);
      }
      // A measured size within the limit parses directly; the index row names decoded bytes.
      if (known || exact || !r.body) return await r.json();
      // Unknown decoded size: stream and count, so the guard holds when the header cannot vouch.
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let text = "", bytes = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        bytes += value.byteLength;
        if (bytes > limit) {
          try { reader.cancel(); } catch (e) {}
          const over = megaDeferredError(file, bytes);
          over.sizeApprox = true;      // a lower bound, not the full size
          throw over;
        }
        text += dec.decode(value, { stream: true });
      }
      text += dec.decode();
      return JSON.parse(text);
    } catch (e) {
      if (e && (e.megaDeferred || e.name === "AbortError")) throw e;
      // A 429 on either try may be the front's refusal past the person's request rate (panes_base.js tooFast), which
      // then says the front's sentence where it said "HTTP 429". Its body is read for at most 350 ms, the wait before
      // the retry, so a body that stalls changes no more than that. The one retry waits the refusal's Retry-After,
      // which a newer load ends, or 350 ms when it names none; one over 10 s is not asked again.
      const t0 = Date.now();
      const fast = e.status === 429 ? PanesBase.tooFast(429, await Promise.race([
        e.res.json().catch(() => null), new Promise((ok) => { setTimeout(ok, 350, null); })]), e.res) : null;
      if (fast) e.message = fast.error;
      if (attempt >= 1 || (fast && fast.wait < 0 && PanesBase.retryAfterMs(e.res) !== null) ||
          (e.status >= 400 && e.status < 500 && ![408, 429].includes(e.status))) throw e;
      if (fast && fast.wait >= 0) await new Promise((ok, no) => {
        const stop = () => { clearTimeout(t); no(new DOMException("The operation was aborted.", "AbortError")); };
        const t = setTimeout(ok, fast.wait);
        if (signal) { if (signal.aborted) stop(); else signal.addEventListener("abort", stop, { once: true }); }
      });
      else await new Promise((res) => { setTimeout(res, Math.max(0, 350 - (Date.now() - t0))); });
    }
  }
}

// Names the file and its size and offers the per-function slice (live serve) and the full load.
function showMegaBanner(file, size, sizeApprox) {
  clearKernelLoadError();
  let b = document.getElementById("megaBanner");
  if (!b) {
    b = document.createElement("div");
    b.id = "megaBanner";
    b.className = "diffbanner warn";
    b.setAttribute("role", "alert");
    _noticeStrip().appendChild(b);
  }
  b.dataset.file = file;
  b.innerHTML =
    `<b>${esc(file)}</b> is <b>${sizeApprox ? "over " : ""}${fmtMB(size)}</b> ` +
    `— not loaded automatically ` +
    `(over the ${fmtMB(MEGA_LIMIT)} guard: a load this size can freeze the ` +
    `tab for many seconds). ` +
    `<span id="megaFns" class="mega-fns">${KElapsed.wait("checking for per-function loading…")}</span> ` +
    `<button type="button" id="megaLoadAnyway">load whole ` +
    `artifact anyway</button>`;
  $("megaLoadAnyway").onclick = () => {
    megaConsent.add(file);
    clearMegaBanner();
    KSubject.navigate({ file });
  };
  // The per-function choices from the slice op's ~300 B descriptor; a failed read leaves only the whole-file button.
  fetchJsonRetry("api/artifact_slice?name=" + encodeURIComponent(file))
    .then((sk) => {
      const bn = document.getElementById("megaBanner");
      const host = document.getElementById("megaFns");
      if (!bn || bn.dataset.file !== file || !host) return;
      const fns = (sk.slice && sk.slice.functions) || [];
      if (!fns.length) { host.textContent = "(it lists no functions)"; return; }
      const meta = (sk.slice && sk.slice.functions_meta) || {};
      const lmap = FnNames.labels(fns);
      const sel = document.createElement("select");
      sel.id = "megaFnPick";
      fns.forEach((fn) => {
        const o = document.createElement("option");
        o.value = fn;
        const m = meta[fn] || {};
        o.textContent = lmap.get(fn) +
          (m.insns ? ` (${localeNum(m.insns)} inst)` : "");   // app_nav.js: one formatter for every row
        o.title = fn;
        sel.appendChild(o);
      });
      // a deep link's function is preselected, not silently the first
      if (hashExtras && hashExtras.file === file && hashExtras.func &&
          fns.includes(hashExtras.func))
        sel.value = hashExtras.func;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.id = "megaOpenFn";
      btn.textContent = "open one function";
      btn.title = "Load only this function's sections; others load when you pick them";
      btn.dataset.tip = "help";
      btn.onclick = () => {
        cancelSubjectLoad();
        const navigation = KSubject.acceptHash(location.hash);
        clearMegaBanner();
        loadArtifactSlice(file, sel.value, { navigation });
      };
      host.innerHTML = "";
      host.append(btn, sel);
    })
    .catch(() => {
      const bn = document.getElementById("megaBanner");
      const host = document.getElementById("megaFns");
      if (bn && bn.dataset.file === file && host)
        host.textContent = "(the function list could not be read, so only the whole artifact can be loaded)";
    });
}
function clearMegaBanner() {
  const b = document.getElementById("megaBanner");
  if (b) b.remove();
}

// Cancel at intent start, including an invalid link. No completion can leave its loading flag or target behind.
function cancelSubjectLoad() {
  ++loadTok;
  loadReload = null;
  if (loadAbort) { loadAbort.abort(); loadAbort = null; }
  lookTok++; lookFetching = false; lookWant = null;
  partialWant = null;
  if (sliceBuilding) sliceBuilding.want = null;
  hashExtras = null;
  loadTarget = loadedFile;
  document.body.classList.remove("ks-loading-kernel");
  window.KElapsed?.loading($("sassPane"), false);
  if (FUNC) $("func").value = FUNC;
}

function subjectLoadCurrent(tok, owner) {
  if (tok !== loadTok) return false;
  if (!window.KSubject || KSubject.ownsNavigation(owner)) return true;
  cancelSubjectLoad();
  return false;
}

// One function's slice, rendered under the artifact's own identity; the `slice` marker keeps the UI honest.
async function loadArtifactSlice(file, fn, opts, hx) {
  const owner = opts?.navigation || window.KSubject?.navigation();
  if (window.KSubject && !KSubject.ownsNavigation(owner)) return false;
  if (opts?.reload && opts.reload !== reloadPending) return false;
  loadReload = opts?.reload || null;
  if (window.FnLens) FnLens.noteLoad(file);     // a person's pending pick of another file ends (fnlens.js)
  if (loadAbort) { loadAbort.abort(); loadAbort = null; }
  const ac = loadAbort = new AbortController();
  const tok = ++loadTok;
  loadTarget = file;
  if (sliceBuilding && sliceBuilding.file !== file) sliceBuilding.want = null;   // a pick on the file left
  let data;
  try {
    data = await fetchJsonRetry(
      "api/artifact_slice?name=" + encodeURIComponent(file) +
      "&function=" + encodeURIComponent(fn) +
      "&sections=" + firstSections().join(","), ac.signal);
  } catch (err) {
    if (!subjectLoadCurrent(tok, owner) || (err && err.name === "AbortError")) return false;
    loadFailure = { file, error: err };
    if (loadTarget === file) loadTarget = loadedFile;   // nothing newer claimed it: the kernel on screen is the target again
    if (window.FnLens) FnLens.noteLoad(file, true);
    showKernelLoadError(file, err);
    window.SassFirst?.open();            // no listing will draw: the reads that wait for one go now
    // a failed slice leaves the previous function on screen, so the selector says that one
    if (FUNC) try { $("func").value = FUNC; } catch (e) {}
    return false;
  }
  if (!subjectLoadCurrent(tok, owner)) return false;
  // The response answers one function, but a same-file intent may have changed while it was in flight. Keep the
  // reload's owner and fetch that function's rebuilt bytes before publishing anything from this response.
  if (opts?.reload && opts.reload.choice !== undefined) {
    hx = opts.reload.choice;
    const funcs = data.slice?.functions || [];
    const want = hx?.func && funcs.includes(hx.func) ? hx.func : funcs[0];
    if (want && want !== fn) return loadArtifactSlice(file, want, opts, hx);
  }
  sliceConsent = { file, fn };
  // ride the deferred-extras slot so loadKernel selects this function; a reopen keeps the rest of its navigation's
  // extras (a deep link's version)
  hashExtras = hx ? Object.assign({}, hx, { file, func: fn }) : { file, func: fn, version: null };
  return loadKernel(file, data, { ...opts, navigation: owner });
}

// The slice a consented file reopens: the function the navigation asks for, else the one last opened; null when the
// artifact no longer has it (a rebuild renamed it), so the banner asks again.
async function sliceAgainFn(file) {
  let fns = [];
  try {
    const d = await fetchJsonRetry("api/artifact_slice?name=" + encodeURIComponent(file));
    fns = (d && d.slice && d.slice.functions) || [];
  } catch (e) { return null; }
  // read after the wait: a navigation to this file meanwhile names its function in the extras slot
  const want = (hashExtras && hashExtras.file === file && hashExtras.func) || (sliceConsent && sliceConsent.fn);
  return fns.includes(want) ? want : null;
}

// livebuild.js: a slice build of `file` (the file on screen by default) was sent; it ends with endSliceBuild(token).
// Called again with the same token when the reply names the build's artifact.
function beginSliceBuild(token, file) {
  const want = sliceBuilding && sliceBuilding.token === token ? sliceBuilding.want : null;
  sliceBuilding = { token, file: file || loadedFile, want };
}
// The verdict ends the wait (app.js adoptSlice) -> the pick that waited, if any. One build runs at a time, so the
// verdict is that build's, whatever name it saved under.
function takeSliceWant() {
  if (!sliceBuilding) return null;
  const want = sliceBuilding.want;
  sliceBuilding = null;
  return want;
}
// The build ended with no verdict adopted (failed, cancelled, stale, or answered elsewhere): a pick that waited opens
// now, from the artifact of record, while this file is still the one on screen and no navigation has moved on.
function endSliceBuild(token) {
  if (!sliceBuilding || sliceBuilding.token !== token) return;
  const { file, want } = sliceBuilding;
  sliceBuilding = null;
  // The build's phase-A slice still on screen: what it left out is nowhere now (the save or the cancel takes the fast
  // file), so it reads as absent, as a cancelled partial view's sections do.
  const d = DATA;
  if (loadedFile === file && d && d.slice && (d.slice.read_from || d.slice.awaits_verdict)) {
    const omitted = d.slice.sections_omitted || [];
    d.slice = Object.assign({}, d.slice, { sections_omitted: [], awaits_verdict: false });
    delete d.slice.read_from;
    omitted.forEach((n) => { try { if (SECTION_REFRESH[n]) SECTION_REFRESH[n](false); } catch (e) { /* redrawn on use */ } });
  }
  settlePartial();
  if (want && want !== FUNC && loadedFile === file && loadTarget === file) loadArtifactSlice(file, want);
}

// A build of a megakernel opened one function at a time stays that way (livebuild.js fast_sections and
// inline_slice): {function, sections} while this file's function on screen is the one resident function, else null.
// The sections are the open path's, plus the open panes' (a whole-view build parsed ~85 MB per megakernel build).
function sliceBuild() {
  if (LOOK || !DATA || !FUNC || !sliceConsent || sliceConsent.file !== loadedFile) return null;
  // Manual verify saves nothing until the proof is asked for, so a pick could read only the previous build: those
  // builds stay whole.
  if (window.KSettings && KSettings.get("edit.splitMode") === "manual") return null;
  const resident = Object.keys(COMPILE_FUNCTIONS);
  if (resident.length !== 1 || resident[0] !== FUNC) return null;
  const sections = firstSections();
  Object.keys(PANE_SECTIONS).forEach((id) => {
    const el = $(id);
    if (el && el.style.display !== "none")
      PANE_SECTIONS[id].forEach((n) => { if (!sections.includes(n)) sections.push(n); });
  });
  return { function: FUNC, sections };
}

// A slice names the full artifact's functions (its descriptor), else the resident keys; in the order the source
// defines them (FnLens.sourceOrder), which every menu of them shares.
function artifactFuncs() {
  const funcs = (DATA && DATA.slice && Array.isArray(DATA.slice.functions) && DATA.slice.functions.length)
    ? DATA.slice.functions
    : (DATA && DATA.partial && Array.isArray(DATA.partial.functions) && DATA.partial.functions.length)
      ? DATA.partial.functions : Object.keys(COMPILE_FUNCTIONS);
  return window.FnLens && FnLens.sourceOrder ? FnLens.sourceOrder(funcs) : funcs.slice();
}

// Resident functions select directly; a slice loads the function's own slice. False for an unknown name.
function requestFunc(fn, opts) {
  if (!fn || !DATA) return false;
  if (functionSection(fn)) {
    // Every explicit resident selection supersedes an in-flight load, or a stale slice paints over it.
    ++loadTok;
    loadReload = null;
    if (loadAbort) { loadAbort.abort(); loadAbort = null; }
    partialWant = null;                // a pick back to the function on screen drops one still waiting
    if (sliceBuilding) sliceBuilding.want = null;
    if (FUNC !== fn) selectFunc(fn);
    return true;
  }
  if (DATA.slice && (DATA.slice.functions || []).includes(fn) && sliceBuilding &&
      sliceBuilding.file === loadedFile && !opts) {
    sliceBuilding.want = fn;          // the verdict, or the build's end, opens it
    return true;
  }
  if (DATA.slice && (DATA.slice.functions || []).includes(fn)) {
    // the artifact on screen owns the request, never loadTarget, which a deferred navigation may move
    loadArtifactSlice(DATA.slice.artifact_file || loadedFile, fn, opts);
    return true;
  }
  // a reader's pick waits for the whole view; a caller with its own load options cannot be answered now
  if (DATA.partial && (DATA.partial.functions || []).includes(fn) && !opts) {
    partialWant = { file: loadedFile, fn };
    return true;
  }
  return false;
}

function sliceBadgeHtml(data) {
  const s = data && data.slice;
  if (!s || !s.function) return "";
  return ` <span class="badge warn ks-slice-badge" title="slice: ${esc(fnLabel(s.function))}: per-function slice of ` +
    `${esc(s.artifact_file || "")} (${fmtMB(s.total_bytes || 0)} full): ` +
    `only this function is loaded; for cross-function views, reselect the ` +
    `kernel and pick 'load whole artifact anyway'">` +
    `slice: ${esc(fnLabel(s.function))}</span>`;
}

// Phase A of a two-phase recompile (serve/phased.py): real machine code, nothing split or proven yet.
// The artifact says so itself; an empty `parts` on a finished build only means nothing was splittable.
function isPartialArtifact(data) {
  return !!data && data.phase === "unsplit";
}

// Pre-verify: phase A or the eager parts view; the serve refuses ops reading server state (409 upgrade_pending)
// until phase B. SNAPSHOT_SOURCES: rows of the re-certified snapshot pipeline (serve/latency_ops.py).
const SNAPSHOT_SOURCES = new Set(["immutable-snapshot", "snapshot-analysis"]);
function isPreVerifyArtifact(data) {
  // The outstanding-proof flag, not the phase name: 'parts' is terminal in verify.mode manual.
  return !!data && data.upgrade_pending === true;
}

// Deferring the per-load reads by one task measured slower: a third /api/patches per build, and
// the reference probe 8.5 s late behind the inline-SASS leg in the serve's single lane.

// What a verbatim build is (docs/VERIFY_MODES.md "off"): the proof badge's tip and the Split Source pane's note.
const VERBATIM_TIP = "This build is NVCC's compile of the source as written, with NVCC's own line information. " +
  "Nothing was split into sub-expressions, so no identity proof was needed, and each SASS row links to its " +
  "statement and line rather than to a sub-expression.";
// What a quick build is (docs/VERIFY_MODES.md "quick"), counted over every function (pipeline_rows.py quick_counts),
// because the badge stands for the build and is painted before a function is chosen: the proof badge's tip. It counts
// plain rows whenever there are any, because a function whose code the split did not change still has plain rows where
// the split's lines are not its own (a header the split compile read from the original, quick_rows' misread).
function quickTip(data) {
  const qs = Object.values(data.functions || {}).map((f) => f && f.quick).filter(Boolean);
  const sum = (k) => qs.reduce((total, q) => total + Number(q[k] || 0), 0);
  const n = (k) => sum(k).toLocaleString("en-US");
  return "This SASS is NVCC's compile of your source as written, and no identity proof ran. " + (!qs.length ? ""
    : `${n("split")} of ${n("rows")} rows link to the sub-expression they came from, because one compile of the ` +
      "split made the same instructions there" +
      (sum("plain") ? `; the other ${n("plain")} link to their statement line.` : "."));
}

// The failed proof's tip when its build carries no proof note: a share's or a visitor's view keeps the verdict and
// drops the note (artifact_view.py), whose text the person who built it chose.
const DIFFERS_TIP = "The split and unsplit builds made different machine code.";

function equivBadgeHtml(data) {
  if (isImportedArtifact(data))
    return window.KImport ? KImport.badgeHtml(data)
      : '<span class="badge info">imported</span>';
  if (data.unbuilt) return '<span class="badge eq-proof info">not built yet</span>';
  const eq = data.equivalence;
  const note = esc(String((eq && eq.note) || "")
    .replace("machine code verified identical (instruction text + 128-bit encodings + all non-debug ELF sections byte-identical; both sides compiled through one canonical proof link with identical argv — the ONE proof form)",
      "identical instruction text, 128-bit encodings and non-debug ELF; same compiler arguments")
    .replace("file-level salvage (cached verdicts)", "file-level proof (cached)")
    .replace("diverging remainder tracking-only:", "tracking-only remainder:"));
  if (!data.compiled) return '<span class="badge eq-proof bad">compile error</span>';
  // A verbatim build (verify "off": the person's Split mode off, an agent's own, or a busy box's
  // shed, box_level.py, which says why in its own words first; one from before the field says it in its equivalence
  // note, Waveform.isVerbatim) has no split, so it never shows a ✓ or "identical". Its words fit the room the pending
  // face keeps (EQ_ROOM, and the narrow header's 16ch), so no width cuts them; the tip says the rest. A shed dropped
  // the split the person asked for, so its badge takes the warning colour as well as its reason in the tip.
  const shed = data.shed && data.shed.line ? String(data.shed.line) + " " : "";
  if (Waveform.isVerbatim(data) || shed)
    return '<span class="badge eq-proof ' + (shed ? "warn" : "info") + '" title="' + esc(shed + VERBATIM_TIP) + '">' +
      'as written</span>';
  // A quick build (the person's Split mode quick) proved nothing either: its SASS is nvcc's compile, so it never
  // shows a ✓ or "identical", and its tip counts the rows the split placed.
  if (data.quick) return '<span class="badge eq-proof info" title="' + esc(quickTip(data)) + '">quick split</span>';
  // A same tree (pipeline.py same_tree) compared no two builds, from its early view on: its cubin is its one compile.
  if (data.same_tree) return '<span class="badge eq-proof info" title="Nothing of this source\'s own was split, so ' +
    'the split build is the first compile itself: no second compile and no identity proof ran.">nothing split</span>';
  // Phase A has zero parts because the split has not run; it never borrows "nothing split" or a ✓. A parts view
  // whose proof is still out (upgrade_pending) has no verdict either, so it never reads as "SASS differs". The
  // badge has the ✓ badge's box (the glyph in a 1em cell, a label of the same length), so the proof landing moves
  // nothing beside it.
  const pending = isPartialArtifact(data) || isPreVerifyArtifact(data);
  if (pending || (!eq && data.verified === false && (data.parts || []).length)) {
    if (!pending || !window.LiveEdit?.isVerifyingCurrent?.())
      return '<span class="badge eq-proof warn eq-pend" title="This build has no completed identity proof.">unverified</span>';
    return '<span class="badge eq-proof warn eq-pend" title="This SASS is your source ' +
      'compiled as written, so the machine code is real and final. ' +
      (isPartialArtifact(data) ? 'Until the split lands nothing is verified and there are no part links.'
        : 'The proof that the split build makes the same machine code is still running.') + '">' +
      KElapsed.wait("verifying…", KElapsed.start(data), {spinner: false}) + '</span>';
  }
  // The split search's record (pipeline.py split_search): what it kept whole, and whether a finer split is still
  // being looked for in the background (serve/split_refine.py, splitrefine.js).
  const search = data.split_search && typeof data.split_search === "object" ? data.split_search : null;
  // With zero parts the green badge would be vacuously true.
  if (!(data.parts || []).length)
    return search && search.state === "searching"
      ? '<span class="badge eq-proof info" title="No identical split was found in two rounds; the source is shown ' +
        'unsplit while a finer search runs in the background.">nothing split</span>'
      : '<span class="badge eq-proof info">nothing split</span>';
  // The proof transcript in eq.note stays for agents; the face keeps only a kernel-scoped proof's limit.
  const scope = Array.isArray(data.verify_scope) && data.verify_scope.length
    ? " (only " + esc(data.verify_scope.join(", ")) + "; the other kernels are not verified)" : "";
  const kept = search && search.whole > 0 ? Number(search.whole) : 0;
  const whole = kept ? kept + (kept === 1 ? " statement" : " statements") + " shown whole" : "";
  const searchNote = !kept ? "" : search.state === "refining"
    ? `. Split verified. ${whole} while a finer split is checked.`
    : search.state === "exact" ? `. Split verified. ${whole}, because splitting them changes the machine code.` : "";
  return eq && eq.identical
    ? `<span class="badge eq-proof ok" title="SASS identical: the split and unsplit builds produce the same machine code${scope}${searchNote}"><span class="eq-g">✓</span><span class="hdr-lbl">&nbsp;identical</span></span>`
    : `<span class="badge eq-proof bad" title="${note || DIFFERS_TIP}">SASS differs</span>`;
}

// The build's line, then what it means, in the proof badge's tip (app_sass.js renderProofTip).
function buildStatus(data, file) {
  const skipped = data.stmts_skipped || 0;
  // an artifact that records no count says nothing of it (it read "undefined stmts split")
  const split = Number.isInteger(data.stmts_transformed) ? data.stmts_transformed : null;
  let line = `${data.arch} · ptxas ${data.ptxas_opt}` +
    (skipped > 0 ? ` · ${split ?? "?"} split / ${skipped} skipped` : split != null ? ` · ${split} stmts split` : "");
  let why = skipped > 0 ? "Skipped statements retain original lines; identity checks cover the whole kernel." : "";
  // Multi-file project builds keep statements whole by design; "0 split / 796 skipped" read as failure.
  if (!data.stmts_transformed && skipped > 0 && (data.files || []).length > 1) {
    line = `${data.arch} · ptxas ${data.ptxas_opt} · project build — statements keep original lines`;
    why = `${skipped} unsplit statements; precise attribution, whole-kernel identity checks.`;
  }
  const search = splitSearchWhy(data, file);
  if (search) why += (why ? "\n" : "") + search;
  if (isImportedArtifact(data)) {
    const imp = data.import || {};
    line = `${data.arch} · imported from ${imp.dsl || "a DSL"}` +
      (imp.dsl_version ? ` ${imp.dsl_version}` : "") + " · no split";
    why = "DSL lineinfo maps SASS to Python lines; no sub-expression split.";
  }
  if (data.slice && data.slice.function) {
    line += ` · slice: ${fnLabel(data.slice.function)}`;
    why += (why ? "\n" : "") + `Only this function is loaded; full artifact ${fmtMB(data.slice.total_bytes || 0)}.`;
  }
  if (data.unbuilt) line = "Agent workspace · not built yet";
  return line + (why ? "\n" + why : "");
}

// How the split search went (pipeline.py split_search, with its "compiles"), and the background search for a finer
// split that follows a search left unfinished (serve/split_refine.py, as splitrefine.js last read it).
function splitSearchWhy(data, file) {
  const s = data.split_search && typeof data.split_search === "object" ? data.split_search : null;
  if (!s) return "";
  const plural = (n, one) => `${n} ${one}${n === 1 ? "" : "s"}`;
  const tried = Number.isInteger(s.compiles) ? `${plural(s.compiles, "trial compile")} of the split` : "";
  const out = [];
  if (s.state === "verbatim") out.push("Split search: none, the source compiled as written.");
  else if (s.state === "quick") out.push("Split search: none, quick mode places rows with one split compile.");
  else if (s.state === "exact")
    out.push(`Split search: ${tried || "done"}. It finished: ` + (s.whole > 0
      ? `each of the ${plural(s.whole, "statement")} kept whole changes the machine code when split.`
      : "no statement had to stay whole for the machine code to match."));
  // the build names why no background search follows it (a focused build, a line-table fallback), else one goes on
  const after = s.no_refine ? `; no background search follows (${s.no_refine}).` : "; a background search goes on.";
  if (s.state === "refining")
    out.push(`Split search: ${tried || "done"}. ${plural(s.whole || 0, "statement")} stay whole, not yet tried ` +
      "alone" + (s.memory ? ", as the last build's verdicts left them" : "") + after);
  else if (s.state === "searching")
    out.push(`Split search: ${tried || "done"}. It found no identical split, so the source shows unsplit` + after);
  // the background search's last reading of this very build: none for an old version on screen or another build
  const look = typeof LOOK !== "undefined" && LOOK;
  const r = look || s.no_refine ? null : window.KSplitRefine?.last?.(file, data.split_search);
  if (r && (s.state === "refining" || s.state === "searching")) {
    const spent = Number.isInteger(r.trials) ? ` after ${plural(r.trials, "trial compile")}` +
      (typeof r.secs === "number" ? ` in ${Math.round(r.secs)} s` : "") : "";
    const said = {
      running: "running.",
      ready: `found a finer split${spent}; a build publishes it.`,
      exact: `finished${spent}: no finer split exists.`,
      stopped: `stopped${spent}` + (r.reason ? `: ${r.reason}.` : "."),
      failed: `failed${r.reason ? ": " + r.reason : ""}.`,
    }[r.state];
    if (said) out.push("Background search: " + said);
  }
  return out.join("\n");
}
// A new reading of the background search repaints the hover of the kernel it is about (splitrefine.js tick).
function repaintBuildStatus(file) {
  if (typeof DATA === "undefined" || !DATA || !file || file !== window.KSubject?.current?.()?.file) return;
  STATUS_BUILD = buildStatus(DATA, file);
  renderProofTip();
}

// A rebuild keeps this kernel's last verdict until the new proof answers. An unresolved artifact never earns
// a verdict, and opening a different kernel never borrows one.
let lastEquiv = null;
// A lone proof badge is as wide as its words, and a hidden copy of its widest face, "verifying…" and its
// clock, keeps that face's room beside it (chrome.css #equiv > .eq-room), so a verdict landing moves nothing. The
// copy is the pending badge itself, so it has its styles; its words ride an attribute, so the header's text stays
// the verdict's alone.
const EQ_ROOM = '<span class="badge eq-proof warn eq-pend eq-room" aria-hidden="true" data-room="' +
  /* not a wait: the hidden room for the pending face, never shown */ "verifying…" + ' 99.9 s"></span>';
function paintEquiv(data, file) {
  const pending = isPartialArtifact(data) || isPreVerifyArtifact(data);
  let html = equivBadgeHtml(data);
  // a verified build whose split search left a finer split to find is followed until it is found
  if (!pending) window.KSplitRefine?.seen?.(data, file);
  const working = !(typeof LOOK !== "undefined" && LOOK);
  // The last build's verdict stands in while a proof is out. A verbatim build's view, pending only its save, has its
  // own badge from the start, so it never shows the last build's ✓; and a verbatim build gave no verdict, so a split
  // build's proof after it shows its own "verifying…", never "as written" (docs/VERIFY_MODES.md). A quick build is
  // the same.
  const verbatim = Waveform.splitMode(data) !== "full";
  if (working && pending && !verbatim && window.LiveEdit?.isVerifyingCurrent?.() && lastEquiv?.file === file &&
      lastEquiv.verdict)
    html = lastEquiv.html;
  else if (working) lastEquiv = pending ? null : {file, html, verdict: !verbatim};
  // beside a slice's or an import's badge the badges share their room, as they did before
  const slice = sliceBadgeHtml(data);
  // The badge takes the focus (renderProofTip), so a reader on it stays on the new one rather than dropping to the page,
  // and one on another control here (an import's Follow) stays on that control, drawn again under the same id.
  const was = $("equiv").contains(document.activeElement) ? document.activeElement : null;
  $("equiv").innerHTML = html + (!slice && html.includes("eq-proof") ? EQ_ROOM : "") + slice;
  renderProofTip();      // the build's facts ride the new badge's tip (app_sass.js)
  if (was) {
    // an import's badge (#impBadge) that gives way to a proof badge hands the focus on as the proof badge
    // does
    const again = (was.id && document.getElementById(was.id)) ||
      (was.matches(".badge") ? document.querySelector("#equiv > .badge[tabindex]:not(.eq-room)") : null);
    again?.focus({ preventScroll: true });
  }
}
document.addEventListener("kscope:source-mapping-ready", () => {
  if (DATA && (isPartialArtifact(DATA) || isPreVerifyArtifact(DATA))) paintEquiv(DATA, loadedFile);
});

// {file, cubin, at}: the build of this page whose artifact is on screen (loadKernel), for the SASS build chip while
// its version is not saved yet (sassarch.js).
let builtHere = null;
function builtHereAt(file, cubin) {
  const b = builtHere;
  return b && b.file === file && (!b.cubin || !cubin || b.cubin === cubin) ? b.at : null;
}

// The panes whose content gets finer when phase B lands say so (style.css body.artifact-partial).
function markArtifactPartial(data) {
  document.body.classList.toggle(
    "artifact-partial", isPartialArtifact(data) && !!data.compiled);
  // NVRTC's preview of the split, until nvcc's view replaces or confirms it (lineinfo_split/nvrtc_preview.py); a
  // preview whose build ended without nvcc's view (partialEnded) stays marked, as unchecked
  const preview = !!data && !!data.preview && !!data.compiled;
  document.body.classList.toggle("artifact-preview", preview);
  document.body.classList.toggle("artifact-preview-unchecked", preview && !data.partial);
}

// True when this call painted the kernel, false when a newer load superseded it (callers then bail).
// `inlineData` renders bytes in hand (phase A under the verified identity); `opts.look` paints a frozen version.
async function loadKernel(file, inlineData, opts) {
  const owner = opts?.navigation || window.KSubject?.navigation();
  if (window.KSubject && !KSubject.ownsNavigation(owner)) return false;
  if (opts?.reload && opts.reload !== reloadPending) return false;
  loadReload = opts?.reload || null;
  const welcome = document.querySelector(".ks-welcome");
  if (welcome) welcome.remove();
  const tok = ++loadTok;
  loadTarget = file;
  if (window.FnLens) FnLens.noteLoad(file);     // a person's pending pick of another file ends (fnlens.js)
  if (sliceBuilding && sliceBuilding.file !== file) sliceBuilding.want = null;   // a pick on the file left
  loadFailure = null;
  if (hashExtras && hashExtras.file !== file) hashExtras = null;
  if (pendingSrcFile && pendingSrcFile.file !== file) pendingSrcFile = null;
  let data;
  // A new navigation aborts the previous transfer: switching away from a 100 MB artifact took 8.1 s.
  if (loadAbort) { loadAbort.abort(); loadAbort = null; }
  // the pipe column asks for the whole artifact by name before its bytes arrive
  if (!inlineData && window.Panes && Panes.primePipesFor && KINDEX[file] && KINDEX[file].arch)
    Panes.primePipesFor(file, KINDEX[file].arch);
  if (inlineData) data = inlineData;
  else try {
    const ac = loadAbort = new AbortController();
    // loading.css gives the empty SASS pane one line saying so; the newest load owns the flag
    document.body.classList.add("ks-loading-kernel");
    window.KElapsed?.loading($("sassPane"), true, "loading SASS", opts?.progressStartedAt ?? performance.now());
    const workspace = (SUBJECTS?.projects || []).find(p => (p.targets || []).some(
      t => t.workspace && t.status === "unbuilt" && t.artifact_name + ".json" === file));
    if (workspace) {
      const reply = await Panes.httpPost("api/agent_workspace", { id: workspace.id });
      if (!reply.json?.ok) throw new Error(reply.json?.error || "Workspace could not be read");
      data = reply.json.view;
    } else data = await fetchArtifactGuarded(file, ac.signal);
    if (tok === loadTok) document.body.classList.remove("ks-loading-kernel");
  } catch (err) {
    if (tok === loadTok) { document.body.classList.remove("ks-loading-kernel"); window.KElapsed?.loading($("sassPane"), false); }
    if (!subjectLoadCurrent(tok, owner) || (err && err.name === "AbortError")) return false;
    if (err && err.megaDeferred && sliceConsent && sliceConsent.file === file) {
      const fn = await sliceAgainFn(file);
      if (!subjectLoadCurrent(tok, owner)) return false;
      if (fn) return loadArtifactSlice(file, fn, { ...opts, navigation: owner },
                                       hashExtras && hashExtras.file === file ? hashExtras : null);
    }
    loadFailure = { file, error: err };
    // Unless a newer navigation or look has claimed it, the kernel still on screen is the target again: readers
    // that wait for loadTarget to match it (a rebuild's reload, a function pick, the history's settled check)
    // would otherwise wait for good.
    if (loadTarget === file) loadTarget = loadedFile;
    forgetFailedPick(file);                    // a pick that never loaded is not the saved one
    if (window.FnLens) FnLens.noteLoad(file, true);   // nor does it jump when the page opens the file later
    if (err && err.megaDeferred)
      showMegaBanner(file, err.size, err.sizeApprox);
    else
      showKernelLoadError(file, err);
    window.SassFirst?.open();            // a banner, no listing: the reads that wait for one go now
    const ksel = $("kernel");
    if (loadedFile && [...ksel.options].some(o => o.value === loadedFile))
      ksel.value = loadedFile;
    // the kernel still on screen keeps its own freshness notice (the boot paints the one it asked for early)
    window.KFreshness?.paint(loadedFile);
    return false;
  }
  // which library frames and headers show is the person's setting: read before the first paint, never after it
  if (window.KSettings && !KSettings.server.read("src.libraryDepth")) await libraryDepthKnown();
  if (!subjectLoadCurrent(tok, owner)) return false;
  if (opts?.admit && !opts.admit(data)) { window.KElapsed?.loading($("sassPane"), false); return false; }
  const endRender = typeof BuildProfile !== "undefined" ? BuildProfile.begin(
    isPartialArtifact(data) ? "phase A render" : "verified artifact render", opts?.clock) : () => {};
  try {
  clearKernelLoadError();
  clearMegaBanner();
  // another file on screen drops the slice answer; a load that never paints (superseded, failed) keeps it
  if (sliceConsent && sliceConsent.file !== file) sliceConsent = null;
  // another kernel starts with its tab strips collapsed, and hidden unless it has several files of its own
  const anotherFile = loadedFile !== file;
  if (anotherFile) {
    libOpenedIn = null;
    document.querySelectorAll(".file-tabs.show-cold").forEach(s => s.classList.remove("show-cold"));
  }
  loadedFile = file;
  // Only a load of another kernel is a person's load in itself (the page's first, a link opened, the browser's Back).
  // A build of this page applying its own artifact (livebuild.js artifactLoadOptions passes `admit`, on every path), a
  // reload of the kernel, or another function or version of the kernel on screen (which the agent paired with the tab
  // opens too) is not: a person who asked for one was seen at their click or key (sayKernelOpen).
  const built = typeof opts?.admit === "function";
  sayKernelOpen(anotherFile && !opts?.reload && !built);
  releaseOnLoad(nameOfFile(file));
  DATA = data;
  // A build's artifact: when it was built is now. Any other load forgets it, so only a build seen here is ever dated
  // by this page's clock.
  builtHere = built ? { file, cubin: data.cubin_sha256 || null, at: Date.now() } : null;
  partialWant = null;               // reloadKernel read it before this load
  settlePartial();
  LOOK = (opts && opts.look) || null;
  if (!LOOK) workingArtifactEpoch++;
  // A working-copy load another path started ends a wanted look, unless the look's fetch is still out.
  if (!LOOK && lookWant && lookWant.file === file && !lookFetching) lookWant = null;
  { const sp = $("sassPane"); if (sp) sp.classList.toggle("svs-reserve", inlineSassBuild()); }
  if (window.IsaLinks && IsaLinks.publishArch) IsaLinks.publishArch(DATA && DATA.arch);
  // the pipe column's one ask, before the rows paint and this load's other requests take the connections
  if (window.Panes && Panes.primePipes) Panes.primePipes(DATA);
  // an imported artifact has no parts field (docs/IMPORT_BINARY.md §6)
  if (isImportedArtifact(DATA) && !Array.isArray(DATA.parts)) DATA.parts = [];
  // Part offsets are already character offsets (the splitter converted clang's byte extents); never convert again.
  // Set before the panes are wired: a pane already open fetches its sections at once, for this artifact's functions.
  COMPILE_FUNCTIONS = DATA.functions || {};
  sectionInFlight.clear();
  wireSectionPanes();
  // Nothing is known about the new artifact's patch state, and the marker-row view does not follow.
  ACTIVE_SASS_RESOLVED = false;
  INSASS_PREPATCH_VIEW = false;
  ACTIVE_SASS_TARGET = 0;
  ACTIVE_SASS_META = null;
  ACTIVE_SASS_OVERRIDES = new Map();
  activeSassTok++;
  // app_state.js: not in a browser someone else's sign-in took over, nor a view that lives only in this page. That view
  // has a disabled #kernel option of its own instead, so every control that reads the select (refcompare.js's Pin this
  // version, sassdiff.js, the unroll and compiler controls) names the reserved subject, which browserkernel.js's net
  // answers, and never the kernel the person came from. The option shows the view's name (a phone's header control).
  if (!opts?.browserOnly) rememberPick(file);
  else {
    ensureKernelOption(file);
    $("kernel").value = file;
  }
  FUNC = null;
  if (INLINE_SASS && INLINE_SASS.file !== file) INLINE_SASS = null;
  resetLineAttr();
  paintEquiv(DATA, file);
  markArtifactPartial(DATA);
  STATUS_BUILD = buildStatus(DATA, file);
  renderProofTip();

  renderVariantBanner(file);

  // Phase "prepare": the document changed, nothing rendered yet. LiveEdit must know the document before
  // renderActiveOrig opens its model, and CrossVal's reset must precede selectFunc.
  announceSubject("prepare");
  deriveFiles();
  buildTabs();
  refreshProjectFiles();   // async: project-only tabs join when the doc lands
  renderActiveOrig();
  renderLegend();
  renderRegLegend();

  const fsel = $("func"); fsel.innerHTML = "";
  const funcs = artifactFuncs();
  const lmap = FnNames.labels(funcs);
  funcs.forEach((fn) => {
    const o = document.createElement("option");
    o.value = fn;
    o.textContent = lmap.get(fn); o.title = funcTip(fn, lmap.get(fn));
    fsel.appendChild(o);
  });
  // A slice holds only the function its link or pick asked for, and a link to a sliced kernel without k shows the
  // size banner again rather than a function, so a slice's URL always names its function. A build's first view
  // (phase A's `partial`) holds only the function being built, which is no proof it is the default, and the whole
  // view later joins in place without a publish, so its URL names its function too.
  const byDefault = defaultFunc(funcs);
  noteDefaultFunc();
  // A deep link's #k= picks the first function directly, so no default subject is published for it.
  const wantFn = (hashExtras && hashExtras.file === file && hashExtras.func &&
                  functionSection(hashExtras.func)) ? hashExtras.func : null;
  const first = wantFn || byDefault;
  if (first) selectFunc(first);
  else {
    // A zero-function artifact skips selectFunc's trace reset, so the previous kernel's trace is dropped here.
    TRACE = null; traceJoinMap = null;
    traceStale = false; traceStaleWhy = null; traceNote = null;
    onTraceReady();
    if (window.OutputPane) OutputPane.showTrace(null, null, null, {});
    if (window.RowWin) { RowWin.release($("sass")); RowWin.release($("ptx")); }
    $("split").innerHTML = ""; $("sass").innerHTML = ""; $("ptx").innerHTML = "";
    window.SassFlow?.clearCurrent();     // no rows: the SM Latency Model keeps no word about the last listing's
    $("vars").innerHTML = ""; $("rf").querySelector("tbody").innerHTML = "";
    // the previous kernel's PTX and Bindings must not paint when their panes show
    Panes.paintWhenShown("ptx", $("ptx"), () => {});
    Panes.paintWhenShown("bindings", $("vars"), () => {});
    $("sassCount").textContent = ""; $("sassCount").title = "";
    // sassInsns too: it is the listing on screen for everything that asks (SrcLevels' rows hook), and the previous
    // kernel's rows left in it sorted this file's functions for the fold verbs
    sassFull = []; sassHidden = 0; sassInsns = [];
    $("ptxCount").textContent = "";
    renderAttribution();
    Panes.highlightPart(null, { force: true });
    window.SassFirst?.open();            // no listing will draw: the reads that wait for one go now
  }
  if (window.LatView && LatView.clearStale) LatView.clearStale();
  // A retained history node may still be active after a reload, so the p0 rows give way to an exact analysis of
  // the active cubin; not pre-verify, where the patch stack still describes the previous build.
  if (isPreVerifyArtifact(DATA) || LOOK) {
    // a look shows the frozen build's own rows, never the working copy's patch stack
    paintActiveSassProvenance();
  } else if (!DATA.unbuilt && AppLive.isLive(KINDEX[file], file)) {
    const name = String(file || "").replace(/\.json$/, "");
    // In this task on purpose: Panes.fetchPatches coalesces the load fan-out into one GET (measured above).
    refreshActiveSass({ name }).catch(() => {});
  } else {
    paintActiveSassProvenance();
  }
  // The initial load fires no 'change', so the reference header refreshes here, in this task (measured above).
  refreshRefStrip();
  // selectFunc announced the settled subject; only a zero-function artifact still needs it.
  if (FUNC == null) announceSubject();
  // The not-found and version notices wait until the named artifact is on screen.
  if (hashExtras && hashExtras.file === file) {
    const hx = hashExtras; hashExtras = null;
    applyHashExtras(hx);
  }
  opts?.loaded?.(data);
  if (tok === loadTok) {
    const shown = FUNC && functionSection(FUNC);
    const waiting = typeof sassHold !== "undefined" && sassHold && shown && sassHold.key === (shown.flow || shown);
    if (!waiting) window.KElapsed?.loading($("sassPane"), false);
  }
  return true;
  } finally { endRender(); }
}

// The function a kernel opens on when no link names one: a slice's own, else the first whose SASS lives in the main
// file (a multi-file TU would otherwise open hover-dead on a header function), else the first with any SASS, else the
// first. The URL leaves #k= out while this function is on screen (DEFAULT_FUNC, subject.js formatHash), so a link
// without k opens it.
function defaultFunc(funcs) {
  if (DATA.slice && functionSection(DATA.slice.function)) return DATA.slice.function;
  const mainBase = fileKeyOf((FILES[0] || {}).path);
  return funcs.find(fn => ((functionSection(fn) || {}).split_insns || [])
                .some(i => i.label == null && i.file === mainBase))
    || funcs.find(fn => ((functionSection(fn) || {}).split_insns || []).length)
    || funcs[0] || null;
}
// defaultFunc of the document on screen, worked out when it loads and again when a build swaps DATA in place
// (app.js adoptWhole, adoptVerdict): {data, func}
let DEFAULT_FUNC = null;
const defaultFuncNow = () => (DEFAULT_FUNC && DEFAULT_FUNC.data === DATA ? DEFAULT_FUNC.func : null);
// None for a slice or a build's first view, which hold one function only, so their URL names it.
function noteDefaultFunc() {
  DEFAULT_FUNC = { data: DATA, func: (DATA.slice || DATA.partial) ? null : defaultFunc(artifactFuncs()) };
}

// One event for any subject change: #kernel and #func are also set programmatically and fire no DOM change.
function announceSubject(phase) {
  syncHiddenKernelsBtn();
  if (phase !== "prepare") window.KFreshness?.paint(loadedFile);
  // One publisher: subject.js resolves the coordinates, updates the URL and dispatches `kscope:subject`.
  if (window.KSubject)
    KSubject.publish({ file: loadedFile, func: FUNC, phase: phase,
                       look: LOOK ? LOOK.vid : null, defaultFunc: defaultFuncNow() });
  if (phase !== "prepare") paintCopyBanner();
}

function selectFunc(fn, preserveTrace) {
  // Choosing a function answers "This link's function is not here"; a version notice stays true. A SASS apply's
  // re-render of the function on screen (rerenderCurrentFunction) chooses nothing, so the notice stays.
  if (!installingActiveSass) _clearKernelHashWarn("func-not-found");
  partialWant = null;                 // a function chosen now outranks one waiting for the whole view
  // a shard listing describes one function's cubin
  if (PATCH_PEEK && PATCH_PEEK.fn !== fn) PATCH_PEEK = null;
  const switched = !(installingActiveSass && fn === FUNC);
  if (fn !== FUNC && !LOOK) workingArtifactEpoch++;
  FUNC = fn; $("func").value = fn;
  if (switched) {
    TRACE = null; traceJoinMap = null;
    traceStale = false; traceNote = null;
    // Clear the previous trace before its links can reach the new function.
    if (window.OutputPane && OutputPane.showTrace)
      OutputPane.showTrace(null, null, null, { loading: true });
  }
  const F = functionSection(fn);
  syncPlainLI();
  syncUnroll1();
  deriveSassRows(F);
  buildLineAttr();
  renderAttribution();
  RM = F.register_map || { bindings: [], by_register: {} };
  bindings = RM.bindings || []; byReg = RM.by_register || {};

  // The artifact carries a parts index per binding; older artifacts match by split line.
  const l2p = {};
  DATA.parts.forEach((p, i) => { l2p[p.out_line] = i; });
  partForBinding = bindings.map(b => (b.part != null) ? b.part : ((b.line in l2p) ? l2p[b.line] : null));
  bindingForPart = {};
  partForBinding.forEach((p, i) => { if (p != null) bindingForPart[p] = i; });

  Panes.setPartBindings(bindings, partForBinding);

  // heat tints and the sass-only anchor filter are per-function counts
  if (srcHeat || (Panes.origHoverMode && Panes.origHoverMode() !== "hover"))
    paintSrcParts();

  // A function whose code lives in another file switches the tabs to that file: its first sub-expression's, else, in
  // a split build, the file of its SASS rows (a header the build kept whole has rows and no sub-expression). A
  // re-render of the function on screen (a SASS apply) leaves the person's tab, and an import keeps its own file first.
  if (FILES.length > 1) {
    const fi = F.split_insns.find(i => i.part != null);
    const ff = fi ? fileOf(fi.part) : switched && !isImportedArtifact(DATA) ? rowsHome() : null;
    if (ff && ff !== activeFile && FILES.some(x => x.path === ff)) {
      activeFile = ff;
      syncTabStrips();
      renderActiveOrig();
    }
  }

  // Anchors must track the plain-lineinfo state, or stale Monaco anchors and hover maps stay behind.
  if (plainActive() !== plainPainted) renderActiveOrig();

  renderRegLegend();
  renderActiveSplit();
  renderSass();
  // PTX and Bindings are hidden by default: they paint when shown (13,000 elements of a megakernel's 24,000), and
  // rows painted then take the pin's and the hovered part's marks
  const marked = (paint) => (late) => { paint(); if (late) Panes.repaintMarks(); };
  Panes.paintWhenShown("ptx", $("ptx"), marked(renderPtx));
  Panes.paintWhenShown("bindings", $("vars"), marked(() => { renderVars(); renderRF(); }));
  refreshOrigAnnotations();
  clearRegHl();
  Panes.highlightPart(null, { force: true });
  onTraceReady();
  // Unless refreshTraces is retargeting: it loads the trace itself, and two no-store megabyte fetches never coalesce.
  if (!retargetingFunc && (switched || !preserveTrace))
    loadTraceFor(fn).then(() => { onTraceReady(); updateWavePane(fn); });
  // Functions are analyzed lazily, so a multi-function artifact pays one nvdisasm pass per selection.
  if (!installingActiveSass && ACTIVE_SASS_TARGET && !PATCH_PEEK &&
      !ACTIVE_SASS_OVERRIDES.has(fn) && loadedFile) {
    refreshActiveSass({
      name: String(loadedFile).replace(/\.json$/, ""),
      target: ACTIVE_SASS_META || ACTIVE_SASS_TARGET,
    }).catch(() => {});
  }
  // The programmatic select fires no change event: this is the only notice followers get.
  announceSubject();
}

// The project file of the selected function's SASS rows to open (app_lines.js fnFileCounts): the one that holds its
// own definition (fnSpansFor), so a kernel that inlines a helper header opens on its own file, else the one most of
// its rows come from. Null when no project file holds a row, or the file's name is ambiguous.
function rowsHome() {
  const rows = f => fileRowsCountable(f) ? fnFileCounts[fileKeyOf(f.path)] || 0 : 0;
  const own = FILES.filter(f => rows(f) && fnSpansFor(f).orig);
  if (own.length === 1) return own[0].path;
  let home = null, most = 0;
  for (const f of FILES) if (rows(f) > most) { home = f.path; most = rows(f); }
  return home;
}

// Whether the SASS rows that name a project file are its own code: not when its basename is ambiguous, nor, in a split
// build, when the producer stamped it line_numbers_unknown (another file's #line may credit it with code it lacks).
function fileRowsCountable(f) {
  return !basenameAmbiguous(fileKeyOf(f.path)) && !(f.line_numbers_unknown && !isImportedArtifact(DATA));
}

// Older single-file artifacts carry no DATA.files; one synthesized file keeps their render path.
function deriveFiles() {
  // An imported artifact never gets an invented `<kernel>.cu`; a sourceless bundle shows one empty read-only tab.
  FILES = (DATA.files && DATA.files.length)
    ? DATA.files
    : isImportedArtifact(DATA)
      ? [{ path: "(no source shipped)", orig_source: "", read_only: true,
           lang: "plaintext", placeholder: true }]
      : [{ path: (DATA.kernel || "source") + ".cu",
           orig_source: DATA.orig_source, split_source: DATA.split_source }];
  LIBFILES = libraryFiles(DATA);
  MAIN = FILES[0].path;
  activeFile = MAIN;
  // project-only tabs are re-derived per artifact, never the previous subject's
  EXTRAFILES = [];
  PROJCTX = null;
}

// Library headers, read-only. An older artifact embeds the text of the ones its rows cite (library_files); a serve's
// build lists every one it read (library_files_index, by label) and the page asks for one header's text with
// library_source when a person opens it, never sooner. The setting src.libraryDepth off lists none, for any artifact.
const libraryDepthOn = () => window.KSettings?.get("src.libraryDepth") !== false;
const LIBTEXT = new Map();        // a header's sha256 -> its text, for the session (a rebuild that read another copy asks again)
const LIBTEXT_MAX = 400;          // headers kept: CuTe's GEMM reads 76
const LIBASK = new Map();         // kernel and sha256 -> the request in flight
// The kernel (its loadedFile) in which a pane has shown a library header, else null. Until one is shown, the headers a
// build only lists show no tab strip on their own, so a one-file kernel's code does not move down when its list lands.
let libOpenedIn = null;
// Called by each pane as it puts the file def `fd` on screen (setActiveFile, editorpane.js refresh): the first library
// header shown for this kernel brings up the tab strips, so a tab leads back to the person's own file. True when it
// rebuilt them, which syncs them too.
function showLibraryStrips(fd) {
  if (!fd || !fd.library || libOpenedIn === loadedFile) return false;
  libOpenedIn = loadedFile;
  buildTabs();
  return true;
}
function libraryFiles(data) {
  if (!libraryDepthOn()) return [];
  const out = (data.library_files || []).map(f => ({
    path: f.path, orig_source: f.source, library: true, insn_count: f.insn_count,
    ...(f.lang ? { lang: f.lang } : {}) }));
  const have = new Set(out.map(f => f.path));
  for (const e of Array.isArray(data.library_files_index) ? data.library_files_index : []) {
    if (!e || e.readable !== true || typeof e.path !== "string" || typeof e.sha256 !== "string" || have.has(e.path))
      continue;
    out.push({ path: e.path, library: true, listed: true, sha256: e.sha256, rows: e.rows, insn_count: e.insn_count,
               orig_source: LIBTEXT.get(e.sha256) });
  }
  return out;
}
// Why a source the build lists cannot be opened (its skip_reason, without how the text was left out), or null.
const libIndexMemo = new WeakMap();
function libraryUnreadable(label) {
  let m = libIndexMemo.get(DATA);
  if (!m) {
    m = new Map((Array.isArray(DATA.library_files_index) ? DATA.library_files_index : [])
      .filter(e => e && typeof e.path === "string" && e.skip_reason).map(e => [e.path, e.skip_reason]));
    libIndexMemo.set(DATA, m);
  }
  const why = m.get(label);
  return why ? librarySentence(String(why).replace(/;\s*(library )?source not (read or )?embedded.*$/, "")) : null;
}
// "this header ..." as one sentence: a refusal's error is written for a person
function librarySentence(why) {
  const s = String(why || "this header cannot be shown").trim().replace(/[.;:]$/, "");
  return s.charAt(0).toUpperCase() + s.slice(1) + ".";
}
// The text of library header `path` of the kernel on screen -> {ok: true, sha256, text} or {ok: false, said}. sha256:
// the copy asked for, or null for whichever copy the kernel's build read (an #include line's header, srcide.js). One
// request per kernel, header and copy at a time, so a reply answers only the header and kernel that asked.
async function librarySource(path, sha256) {
  if (!libraryDepthOn()) return { ok: false, said: "Library headers are turned off in Settings." };
  if (sha256 && LIBTEXT.has(sha256)) return { ok: true, sha256, text: LIBTEXT.get(sha256) };
  const name = nameOfFile(loadedFile), key = [name, path, sha256 || ""].join("\u0000"), look = !!LOOK;
  let ask = LIBASK.get(key);
  if (!ask) {
    ask = Panes.op("library_source", { name, path });
    LIBASK.set(key, ask);
  }
  const r = await ask;
  if (LIBASK.get(key) === ask) LIBASK.delete(key);
  // the serve answers for the kernel's current build: another copy of the header belongs to another build
  if (r && r.ok === true && typeof r.source === "string" && r.path === path && (sha256 == null || r.sha256 === sha256)) {
    LIBTEXT.delete(r.sha256);
    LIBTEXT.set(r.sha256, r.source);
    if (LIBTEXT.size > LIBTEXT_MAX) LIBTEXT.delete(LIBTEXT.keys().next().value);
    return { ok: true, sha256: r.sha256, text: r.source };
  }
  // In a look, the serve answers for the kernel's current build, which read another copy of this header or none: a
  // header changed on disk keeps the serve's own sentence, which is true for every build.
  return { ok: false, said: look && r && (r.ok === true || r.code === "not_a_library_source")
    ? "Only the current build's copy of a header can be shown."
    : librarySentence(r && r.ok === true ? "this header has changed since this build read it" : r && r.error) };
}
// A listed header's text for the kernel on screen: {ok: true} once `f` holds it, else {ok: false, said}, and `f.said`
// keeps why for the levels that show it until a later open asks again.
async function libraryText(f) {
  if (f.orig_source != null) return { ok: true };
  const r = await librarySource(f.path, f.sha256);
  if (!r.ok) { f.said = r.said; return r; }
  LIBFILES.forEach(l => { if (l.sha256 === r.sha256 && l.orig_source == null) l.orig_source = r.text; });
  delete f.said;
  return { ok: true };
}
// A header Go to Definition opens (srcide.js openByUri) joins the kernel's library headers with the text it read, so
// its tab and the Editor pane can show it. Only an open lists one: the reads a Ctrl-hover makes list nothing.
function libraryOpened(path, text, sha256) {
  let f = LIBFILES.find(l => l.path === path);
  if (text == null || (f && f.orig_source != null) || (f && f.sha256 && sha256 && f.sha256 !== sha256)) return;
  if (!f) LIBFILES.push(f = { path, library: true, listed: true, sha256: sha256 || null });
  f.orig_source = text;
  buildTabs();
}
// Opens `path` with show(path), a listed header once its text is here: the tab then opens with its text, never empty.
function openWithText(path, show) {
  const lib = LIBFILES.find(f => f.path === path);
  if (!lib || lib.orig_source != null) { show(path); return; }
  libraryText(lib).then(r => {
    if (!LIBFILES.includes(lib)) return;          // another build or the setting replaced the list meanwhile
    if (r.ok) show(path); else if (window.KStateBar) KStateBar.toast(r.said);
  });
}
// The setting's change: off hides every library frame and header at once; on shows an artifact's own frames again, and
// builds again an artifact built with it off, which has none (pipeline_rows.depth_mark).
function applyLibraryDepth(on) {
  if (!DATA) return;
  if (on && DATA.library_depth === false) {
    // the Build button's own build (splitrefine.js rebuild), never one of unsaved edits behind the person's back
    const L = window.LiveEdit;
    if (!LOOK && L && L.recompile && L.editable() && !L.isDirty() && !L.isBusy()) {
      const go = $("edGo");
      if (go && !go.disabled && go.offsetParent !== null) go.click(); else L.recompile();
      return;
    }
    if (window.KStateBar) KStateBar.toast("This build was made without library frames, so the next build of this " +
                                          "kernel will show them.");
  }
  const row = pinnedRowIndex(), stack = !!STACK;
  LIBFILES = libraryFiles(DATA);
  if (!FILES.some(f => f.path === activeFile) && !LIBFILES.some(f => f.path === activeFile) &&
      !EXTRAFILES.some(f => f.path === activeFile)) activeFile = MAIN;
  buildTabs();
  renderActiveOrig();
  if (!FUNC) return;
  // The same function again, as a SASS apply draws it, keeps a trace. Its redraw releases the selection and closes
  // the stack (kscope:subject), so the same row is selected again, and its stack opens again at its own level.
  rerenderCurrentFunction(true);
  const el = row != null ? sassRow(row) : null;
  if (el && stack) openSourceStack(row);
  if (el && pinnedRowIndex() !== row)
    Panes.pinAnchor({ el, resolveEl: () => sassRow(row), apply: (pick) => selectSassInstruction(el, pick) });
}
// The first paint of a kernel waits for the setting (at most 3 s), so a library list or frame never shows and then goes.
let libraryDepthRead = null;
function libraryDepthKnown() {
  const S = window.KSettings && KSettings.server;
  if (!S || S.read("src.libraryDepth")) return Promise.resolve();
  if (!libraryDepthRead) libraryDepthRead = S.load({ only: ["src.libraryDepth"] }).catch(() => null);
  let timer;
  return Promise.race([libraryDepthRead, new Promise(res => { timer = setTimeout(res, 3000); })])
    .finally(() => clearTimeout(timer));
}
if (window.KSettings) {                 // a harness that loads this file alone has none
  KSettings.on("src.libraryDepth", (on) => applyLibraryDepth(on !== false));
  libraryDepthKnown();
}

// A project document's file map becomes extra tabs here; PROJADOPT keeps the last verified adoption for re-use.
let PROJADOPT = null;
function adoptProjectFiles(pid, tid, ns, docFiles, opts) {
  // keepEditBase restores the tab strip only: the older pre-verify replay reverted a tab the user just saved.
  const keepEditBase = !!(opts && opts.keepEditBase);
  const have = new Set(FILES.map(f => f.path)
    .concat(LIBFILES.map(f => f.path)));
  EXTRAFILES = Object.entries(docFiles || {})
    .filter(([path]) => !have.has(path))
    .map(([path, f]) => ({ path, extra: true,
      orig_source: (typeof f === "string") ? f
        : String((f && f.content) != null ? f.content : "") }));
  PROJCTX = { pid, tid, ns };
  const files = Object.create(null);
  EXTRAFILES.forEach(f => { files[f.path] = f.orig_source; });
  PROJADOPT = { pid, tid, ns, files };
  if (!keepEditBase && window.LiveEdit && LiveEdit.setProjectFiles)
    LiveEdit.setProjectFiles({ pid, tid, ns, files });
}

// A project target's doc files the build does not carry, as dashed tabs whose edits save into the document.
async function refreshProjectFiles(opts) {
  const file = loadedFile;
  const tok = ++projFilesTok;
  const c = (window.KSubject && file)
    ? KSubject.resolveCoords(KSubject.subjects(), file, null)
    : { project: null };
  if (!c.project || c.project === "scratch" || !c.target) {
    // On the project path the old adoption stays until its replacement lands, so a failed fetch keeps dirty tracking.
    EXTRAFILES = []; PROJCTX = null; PROJADOPT = null;
    if (window.LiveEdit && LiveEdit.setProjectFiles) LiveEdit.setProjectFiles(null);
    return;
  }
  // A pre-verify render repaints the same subject a second early and the serve refuses project reads meanwhile,
  // so re-adopt the last verified read and keep the tabs on screen.
  if (isPreVerifyArtifact(DATA) && PROJADOPT &&
      PROJADOPT.pid === c.project && PROJADOPT.tid === c.target) {
    // the strip only: the edit base already holds the user's newer text
    adoptProjectFiles(PROJADOPT.pid, PROJADOPT.tid, PROJADOPT.ns,
                      PROJADOPT.files, { keepEditBase: true });
    buildTabs();
    return;
  }
  // One project_load for the whole follow-up burst (the project pane reads the same document).
  const pt = await Panes.sharedPost("project_load:" + c.project,
                                    "api/project_load", { id: c.project },
                                    { cache: "no-store", ...opts });
  if (!pt.parsed) return;
  const p = pt.json;
  if (tok !== projFilesTok || loadedFile !== file) return;
  if (!p || !p.ok || !p.project) {
    EXTRAFILES = []; PROJCTX = null; PROJADOPT = null;
    if (window.LiveEdit && LiveEdit.setProjectFiles) LiveEdit.setProjectFiles(null);
    buildTabs();
    return;
  }
  const ns = (typeof p.project.updated_ns === "number")
    ? p.project.updated_ns : null;
  adoptProjectFiles(c.project, c.target, ns, p.project.files || {});
  buildTabs();
  // the doc change may have renamed or removed the active tab
  if (activeFile !== MAIN &&
      !FILES.some(f => f.path === activeFile) &&
      !LIBFILES.some(f => f.path === activeFile) &&
      !EXTRAFILES.some(f => f.path === activeFile))
    setActiveFile(MAIN);
  if (pendingSrcFile && pendingSrcFile.file === file &&
      EXTRAFILES.some(f => f.path === pendingSrcFile.path)) {
    const path = pendingSrcFile.path;
    pendingSrcFile = null;
    setActiveFile(path);
  }
}

// A target-less event is a save that may add or remove targets: re-derive the catalog first.
document.addEventListener("kscope:project-built", (e) => {
  const d = (e && e.detail) || {};
  if (!d.project) return;
  // End the shares before the loadedFile gate: a share must never outlive the news that ended it.
  Panes.readChanged("project_load:" + d.project, e);
  Panes.readChanged("project_entries:" + d.project, e);
  if (!loadedFile) return;
  const opts = { kscopeProfile: d.kscopeProfile };
  if (d.target) { refreshProjectFiles(opts); return; }
  const go = () => refreshProjectFiles(opts);
  if (window.AppLive && AppLive.refreshIndex)
    Promise.resolve(AppLive.refreshIndex(null, null, opts)).then(go, go);
  else go();
});

// Display label for a mangled name: "_Z20gelu_forward_kernel2P…" -> "gelu_forward_kernel2(…)",
// "_ZN2ns4axpyIfEEvPT_" -> "axpy<…>(…)", an -rdc build's "__nv_static_…__Z2skPf" -> "sk(…)" (app_lines.js
// fnUnstatic). Never used for lookups.
function fnLabel(fn) {
  fn = fnUnstatic(fn);
  const m = /^_ZN?/.exec(fn || "");
  if (!m) return fn;
  let i = m[0].length, last = null;
  for (;;) {
    const d = /^\d+/.exec(fn.slice(i));
    if (!d) break;
    const n = +d[0];
    const name = fn.slice(i + d[0].length, i + d[0].length + n);
    if (!n || name.length < n) return fn;
    last = name;
    i += d[0].length + n;
  }
  if (!last) return fn;
  return last + (fn[i] === "I" ? /* not a wait: an abbreviated value or static text. */ "<…>" : "") + /* not a wait: an abbreviated value or static text. */ "(…)";
}

function fileOf(p) {
  const part = DATA.parts[p];
  return (part && part.file) ? part.file : MAIN;
}
function activeFileDef() {
  return FILES.find(f => f.path === activeFile)
    || LIBFILES.find(f => f.path === activeFile)
    || EXTRAFILES.find(f => f.path === activeFile) || FILES[0];
}

// "1 file", "2 files": the tab hovers read as sentences, never "file(s)".
const tabCount = (n, word) => n + " " + word + (n === 1 ? "" : "s");
// Device-code files rank first; host-only files and library headers collapse behind one tab that names them.
function buildTabs() {
  // A header the build only lists counts once a pane has shown a library header of this kernel (libOpenedIn).
  const shownLibs = LIBFILES.filter(f => !f.listed || libOpenedIn === loadedFile).length;
  const multi = FILES.length + shownLibs + EXTRAFILES.length > 1;
  // A file's device code: its sub-expressions, else its SASS rows. An import has no parts, and a split build may keep a
  // header whole, so its kernels' rows name it with no sub-expression.
  const partCnt = {}, rowCnt = {};
  (DATA.parts || []).forEach(pt => {
    const f = (pt && pt.file) || MAIN;
    partCnt[f] = (partCnt[f] || 0) + 1;
  });
  Object.values(COMPILE_FUNCTIONS).forEach(F => (F.split_insns || []).forEach(r => {
    if (r.file) rowCnt[r.file] = (rowCnt[r.file] || 0) + 1;
  }));
  const rowsOf = f => fileRowsCountable(f) ? rowCnt[fileKeyOf(f.path)] || 0 : 0;
  const codeOf = f => partCnt[f.path] ? tabCount(partCnt[f.path], "sub-expression")
    : rowsOf(f) ? tabCount(rowsOf(f), "SASS row") : "";
  // files with sub-expressions first, by how many, then files with rows alone
  const weight = f => partCnt[f.path] ? 1e9 + partCnt[f.path] : rowsOf(f);
  const hot = [FILES[0], ...FILES.slice(1).filter(f => weight(f)).sort((a, b) => weight(b) - weight(a))];
  const cold = FILES.slice(1).filter(f => !weight(f));
  const nCold = cold.length + LIBFILES.length + EXTRAFILES.length;
  // what the hidden tabs are, in the label itself: "+3 library headers"
  const coldLabel = "+" + [tabCount(cold.length, "host-only file"), tabCount(EXTRAFILES.length, "project file"),
    tabCount(LIBFILES.length, "library header")].filter(s => !s.startsWith("0 ")).join(", ");
  const setCold = on => {
    document.querySelectorAll(".file-tabs").forEach(s =>
      s.classList.toggle("show-cold", on));
    document.querySelectorAll(".file-tab.ft-more").forEach(b =>
      b.textContent = on ? "− fewer" : coldLabel);
  };
  // The Editor pane's strip (editorpane.js) lists the same files, but a click there picks only that pane's file.
  [$("origTabs"), $("splitTabs"), $("epTabs")].filter(Boolean).forEach(strip => {
    const show = strip.id === "epTabs" ? (path) => EditorPane.show(path) : onTabClick;
    const pick = (path) => openWithText(path, show);
    strip.classList.toggle("multi", multi);
    strip.innerHTML = "";
    if (!multi) return;
    const mkTab = (f, isMain, isCold) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "file-tab"; b.dataset.file = f.path;
      b.textContent = f.path;
      if (isCold) b.classList.add("ft-cold");
      if (isMain) b.insertAdjacentHTML("beforeend", '<span class="ftmain">main</span>');
      b.title = codeOf(f) || "no device code in this artifact";
      b.onclick = () => pick(f.path);
      strip.appendChild(b);
    };
    hot.forEach((f, i) => mkTab(f, i === 0, false));
    cold.forEach(f => mkTab(f, false, true));
    // project-only files: dashed like lib tabs but editable; edits save into the project document
    EXTRAFILES.forEach(f => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "file-tab ft-extra ft-cold";
      b.dataset.file = f.path;
      b.textContent = f.path;
      b.insertAdjacentHTML("beforeend", '<span class="ftproj">proj</span>');
      b.title = "in the project, not in this build — edits save to the project";
      b.onclick = () => pick(f.path);
      strip.appendChild(b);
    });
    LIBFILES.forEach(f => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "file-tab ft-lib ft-cold"; b.dataset.file = f.path;
      b.textContent = f.path;
      b.insertAdjacentHTML("beforeend", '<span class="ftlib">library</span>');
      // a header only Go to Definition opened has neither count: no SASS row cites it
      b.title = "A read-only library header. " + (f.rows != null
        ? tabCount(f.rows, "SASS row") + " inline code from it."
        : f.insn_count != null ? tabCount(f.insn_count, "SASS instruction") + " attributed to it in this artifact."
        : "The build read it, and no SASS comes from it.");
      b.onclick = () => pick(f.path);
      strip.appendChild(b);
    });
    if (nCold) {
      const b = document.createElement("button");
      b.type = "button"; b.className = "file-tab ft-more";
      b.textContent = coldLabel;
      b.title = [cold.length ? tabCount(cold.length, "host-only file") + " with no device code here" : "",
        EXTRAFILES.length ? tabCount(EXTRAFILES.length, "project file") + " not in this build" : "",
        LIBFILES.length ? tabCount(LIBFILES.length, "library header") : ""].filter(Boolean).join(" + ");
      b.onclick = () => setCold(!strip.classList.contains("show-cold"));
      strip.appendChild(b);
    }
    // The files & targets dialog: project-owned artifacts only, scratch has nothing to manage.
    if (PROJCTX) {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "file-tab ft-manage" + (nCold ? " ft-cold" : "");
      b.textContent = /* not a wait: an action label, input hint or layout measurement. */ "manage…";
      b.title = "Add, remove or rename this project's files and targets";
      b.dataset.tip = "help";
      b.onclick = () => {
        if (window.ProjectDialog)
          ProjectDialog.open({ pid: PROJCTX.pid, tid: PROJCTX.tid });
      };
      strip.appendChild(b);
    }
  });
  if (window.EditorPane) EditorPane.files([...FILES, ...EXTRAFILES, ...LIBFILES]);
  syncTabStrips();
  // an open queued for an artifact or lib tab lands once the strip knows the path
  if (pendingSrcFile && pendingSrcFile.file === loadedFile &&
      (FILES.some(f => f.path === pendingSrcFile.path) ||
       LIBFILES.some(f => f.path === pendingSrcFile.path))) {
    const path = pendingSrcFile.path;
    pendingSrcFile = null;
    openWithText(path, setActiveFile);
  }
}

function syncTabStrips() {
  const epFile = window.EditorPane ? EditorPane.file() : null;
  document.querySelectorAll(".file-tab").forEach(t => {
    const on = t.dataset.file === (t.closest("#epTabs") ? epFile : activeFile);
    t.classList.toggle("ft-on", on);
    // the amber dot while a project tab's model has unposted edits
    t.classList.toggle("ft-dirty",
      !t.classList.contains("ft-lib") && !!t.dataset.file &&
      !!(window.LiveEdit && LiveEdit.isFileDirty(t.dataset.file)));
    if (on && t.parentElement &&
        t.parentElement.scrollWidth > t.parentElement.clientWidth &&
        t.scrollIntoView)
      t.scrollIntoView({ block: "nearest", inline: "nearest" });
  });
}

function setActiveFile(path) {
  const lib = LIBFILES.find(f => f.path === path && f.orig_source != null);
  if (!FILES.some(f => f.path === path) && !lib && !EXTRAFILES.some(f => f.path === path)) return;
  activeFile = path;
  if (!showLibraryStrips(lib)) syncTabStrips();
  renderActiveOrig();
  renderActiveSplit();
}

// A manual click drops lingering cross-file marks, so the auto-switch does not yank back.
function onTabClick(path) {
  if (path === activeFile) return;
  setActiveFile(path);
  Panes.highlightPart(null, { force: true });
}

let plainPainted = false;
function renderActiveOrig() {
  plainPainted = plainActive();
  const fd = activeFileDef();
  // library headers carry no parts; hover falls through to the line-level annotation
  Panes.setParts(DATA.parts, fd.orig_source,
    { paint: (fd.library || fd.extra || plainActive())
        ? () => false : (i) => fileOf(i) === activeFile });
  if (window.LiveEdit) LiveEdit.openFile(fd);
  paintSrcParts();
  paintInlineSassDecos();
  annotateOrigLL();
  renderFileNote();
  syncUnroll1();
}

// The split pane is off by default and costs thousands of DOM nodes: render on first show.
let splitWatch = false;

function renderActiveSplit() {
  const pane = $("splitPane");
  if (pane && pane.style.display === "none") {
    if (!splitWatch) {
      splitWatch = true;
      Panes.onFirstReveal(pane, () => { splitWatch = false; renderActiveSplit(); });
    }
    return;
  }
  const fd = activeFileDef();
  if (isImportedArtifact(DATA)) {
    $("split").innerHTML = '<div class="ll-libnote">imported kernel &mdash; ' +
      "no split: every SASS row joins its " + KImport.sourceLang(DATA) + " line. The IR Ladder shows " +
      "the stages in between.</div>";
    return;
  }
  if (fd.extra) {
    $("split").innerHTML = '<div class="ll-libnote">project file &mdash; ' +
      'in the project, not in this build. Edits save to the project ' +
      'document on recompile; it compiles once an <code>#include</code> ' +
      /* not a wait: an action label, input hint or layout measurement. */ 'reaches it or a target has it as <b>main</b> (the manage&hellip; ' +
      'tab adds targets).</div>';
    return;
  }
  if (fd.library) {
    const n = rowsThrough(fd.path);
    $("split").innerHTML = '<div class="ll-libnote">This library header is read-only and never split. ' +
      (n ? `<b>${n}</b> SASS row${n === 1 ? "" : "s"} of <b>${esc(fnBaseName(FUNC) || "")}</b> ` +
           `${n === 1 ? "comes" : "come"} from its lines.`
         : "No SASS row of the selected function comes from it.") +
      "</div>";
    return;
  }
  Panes.renderSplitSource($("split"), fd.split_source, DATA.parts,
    { counts: sassCounts, partIn: (i) => fileOf(i) === activeFile });
  if (plainActive()) {
    const d = document.createElement("div");
    d.className = "ll-libnote";
    d.innerHTML = "plain-lineinfo view &mdash; the SASS pane is on the " +
      "ORIGINAL compile's line attribution; sub-expression joins are off " +
      "(switch the Source pane's highlight mode away from <b>plain " +
      "lineinfo</b> to restore them)";
    $("split").insertAdjacentElement("afterbegin", d);
  }
  if (Waveform.isVerbatim(DATA)) {
    // a verbatim build (verify "off") has no split: this pane shows the source as written. A busy box's shed says why
    // in its own words (box_level.py), as the proof badge's tip does.
    const shed = DATA.shed && DATA.shed.line ? esc(String(DATA.shed.line)) + " " : "";
    const d = document.createElement("div");
    d.className = "ll-libnote ll-verbatim";
    d.title = VERBATIM_TIP;
    d.innerHTML = "No split in this build. " + shed + "It compiled the source as written, so this pane shows it " +
      "as written, and each statement is one part. With <b>Split mode</b> full or quick (Settings &rsaquo; Edit " +
      "loop), a build makes the finer split.";
    $("split").insertAdjacentElement("afterbegin", d);
  }
  const quick = DATA.quick && ((DATA.functions || {})[FUNC] || {}).quick;
  if (quick && quick.plain) {
    // a quick build's rows of changed code are on their statement lines (pipeline_rows.py quick_rows)
    const d = document.createElement("div");
    d.className = "ll-libnote ll-verbatim";
    d.title = quickTip(DATA);
    d.textContent = `Quick split: ${quick.plain} of ${quick.rows} rows of this function are on statement lines ` +
      "(the split changed that code).";
    $("split").insertAdjacentElement("afterbegin", d);
  }
  annotateSplitLL();
  renderFileNote();
}
