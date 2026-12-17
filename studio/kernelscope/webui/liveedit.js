"use strict";
// window.LiveEdit: the edit -> recompile loop of index.html against
// `lineinfo-split serve` (docs/LIVE_LOOP.md §1-§2), driving SrcView's Monaco.
// A first edit drops the part decorations (mappings are claims about the exact
// text) and marks every other pane stale. Ctrl/Cmd-Enter, [recompile] or the
// idle auto-recompile builds; a clean build fires the armed `then` mode. Until
// /api/status answers, the editor stays read-only. The
// default artifact name is <kernel>_live, so a live build never overwrites a
// batch artifact.

(function () {
  const S = {}, T = {};
  const $ = (id) => document.getElementById(id);
  const esc = Panes.esc;
  const LS = (k) => `lps2:${location.pathname}:${k}`;
  const lsGet = (k, dflt) => Panes.lsGet(LS(k), dflt);
  const lsSet = (k, v) => Panes.lsSet(LS(k), v);

  // The page's serve status (panes_base.js statusNow): undefined until it answers, null when it has not, else the status.
  Object.defineProperty(S, "API", { get: () => (window.Panes && Panes.statusSync ? Panes.statusSync() : null) });
  // An imported artifact (IMPORT_BINARY.md §7) is read-only here: its DSL rebuilds
  // it. Look mode keeps the frozen version in its own models (`<file>@<vid>::<path>`),
  // so the working copy's models and undo stacks are never touched.
  // The compile target has one control, the header's GPU (boundary.js): a dispatch
  // sends `gpu_type` and the server derives `arch`. canonA is null until Boundary loads.
  const canonA = (a) => (window.Boundary && Boundary.canonArch)
    ? Boundary.canonArch(a) : null;

  // Never a bare `arch` beside a GPU someone else chose; `arch` alone only when no GPU resolves.
  function archTarget() {
    const out = {};
    // Compile only: the arch the user picked, deliberately, and no GPU.
    const co = (window.Boundary && Boundary.compileOnly) ? Boundary.compileOnly() : null;
    if (co) { out.arch = co; return out; }
    const rgt = window.Boundary ? Boundary.buildGpu(S.DOC.arch, S.DOC.name) : null;
    if (rgt) { out.gpu_type = rgt; return out; }
    // With no GPU, pin the artifact's own arch: a rebuild must never silently change it.
    if (S.DOC.arch) out.arch = S.DOC.arch;
    return out;
  }

  let selectionSequence = 0;  // a new editable selection receives a new epoch
  S.busy = false;             // one in-flight op per client (server has its own lock)
  S.guestRun = null;          // a visitor's build in flight (guestBuild), whose status ask alone may say it waits
  // Result holds belong to the document selection that started the work. Admission remains page-wide.
  const resultWork = new Set();
  S.beginResultWork = function (operation) {
    const owner = { document: operation?.document || S.DOC, selection: operation?.selection ?? S.DOC.selection };
    resultWork.add(owner);
    return () => resultWork.delete(owner);
  };
  // The file watch fires its one queued rebuild only when no build started after its change.
  S.dispatchSeq = 0;
  // They run after the build op clears `busy`, so "settled" must ask this too.
  S.inlineSassInFlight = 0;
  S.busyAuto = false;         // the in-flight RECOMPILE was started by the idle timer
  S.busyAutoName = null;      // ...and the artifact name it builds (cancel target)
  S.staleCancelSent = false;  // one /api/cancel per stale automatic build
  S.busyAutoKeepsWorker = false;  // its cancel stops it at a checkpoint and keeps the warm worker
  S.tick = null;
  S.tickStartedAt = null;
  // The status strip has one owner, the token startTick() returns.
  S.tickSeq = 0;
  // The inline-SASS leg re-prints the last build's summary before its own half,
  // matching it by identity so it never prints another build's numbers. The one
  // forced inline-SASS request waits here for the next patch; never persisted.
  S.inlineSassForce = null;
  // What the last patch ran on, so a forced re-run patches exactly that build.
  S.lastPatchSubject = null;
  const dirtyCbs = [];
  const recompiled = new Set();
  // Verdicts of builds that finished while another kernel was on screen, flushed when it returns.
  const documents = new Map();
  // `extras` are project-only files (in the project document, not this build): they
  // share the artifact key space, so a file joining the build keeps its model and undo
  // stack, and they save through project_save. `documentBase` is the doc text each
  // model was last synced to, sent as base_sha256 (docs/PROJECT_WRITE_BACK.md). It moves
  // on a write-back even when the build then fails, or every fix cycle reads as a conflict.
  // Path-keyed maps use Object.create(null): a file may be called `__proto__`.
  function documentOwner(file = null, look = null) {
    return {file, look, identity: Symbol("source document"), selection: 0, source: null, epoch: 0, operation: null, verify: null, name: "live", arch: null, multi: false, imported: false, twin: null,
      importDsl: null, importNote: "", paths: [""], main: null, base: {}, extras: Object.create(null), extraContext: null,
      documentBase: Object.create(null), opened: null, dirty: false, statusKind: "idle",
      firstPaint: null, verifiedAt: null, build: null, compileError: null, compileErrorSource: null, shot: null, outcome: null,
      status: null, body: null,
      key(path) {return this.file + (this.look ? "@" + this.look : "") + "::" + path;},
      baseKey(rel) {return this.key(this.extras[rel] != null || this.multi ? rel : "");}};
  }
  S.DOC = documentOwner(); S.workingDocument = S.DOC;
  // What paintMode shows for a document's import or twin: the note and the hidden build controls.
  const importMode = (d) => [d.imported, d.importDsl, d.importNote, d.twin].join("\n");
  let statusTemplate = null, bodyTemplate = null;
  function selectDocument(next) {
    if (next === S.DOC) return;
    const status = $("edStatus"), body = $("edStatusBody");
    if (status) {
      statusTemplate ||= status.cloneNode(false);
      S.DOC.status = status;
      status.replaceWith(next.status || statusTemplate.cloneNode(false));
    }
    if (body) {
      bodyTemplate ||= body.cloneNode(false);
      S.DOC.body = body;
      body.replaceWith(next.body || bodyTemplate.cloneNode(false));
    }
    stopTick();
    S.DOC = next;
    if (!S.DOC.look) S.workingDocument = S.DOC;
    // A card refusal does not outlast its document: the card drops a refused edit when another kernel opens. Nor does
    // the stopped clock of a visitor's build (guestBuild), which counts on once it is back in the page (elapsed.js).
    if (!S.DOC.status || ["card-refused", "clock-stopped"].includes(S.DOC.statusKind)) resetStatusToCurrent();
  }
  // The working document of `file`, shown or kept, or null (none kept, a look, or the editor not ready).
  function documentFor(file) {
    const d = !S.DOC.look && S.DOC.file === file ? S.DOC : documents.get(file);
    return d && !d.look && d.file === file && SrcView.isReady() ? d : null;
  }
  // A document holds no unbuilt change: each of its open models reads the document's base.
  const documentClean = (d) => d.paths.every((p) => {
    const t = SrcView.textOf(d.key(p));
    return t == null || t === d.base[p];
  });
  function keepDocument(file, owner) {
    documents.delete(file);
    documents.set(file, owner);
    if (documents.size > 32) for (const [key, value] of documents) {
      if (value === S.workingDocument || value.dirty || value.verify || value.outcome || value.operation?.pending) continue;
      documents.delete(key);
      if (documents.size <= 32) break;
    }
  }
  // A batch kernel's build forks to `<kernel>_live`; one toast per fork so the breadcrumb change is no surprise.
  const forkNoted = new Set();
  const stemOf = (f) => String(f || "").split("/").pop().replace(/\.json$/, "");
  function forkNotice(fromFile, toArtifact) {
    const a = stemOf(fromFile), b = stemOf(toArtifact);
    if (!a || !b || a === b || b !== a + "_live") return null;
    return `Built into ${b}: your ${a} is unchanged. Builds of ${a} keep ` +
      `going to ${b}.`;
  }
  function noteFork(fromFile, toArtifact) {
    const t = forkNotice(fromFile, toArtifact);
    const b = stemOf(toArtifact);
    if (!t || forkNoted.has(b)) return false;
    forkNoted.add(b);
    if (window.KCatalog && KCatalog.toast) KCatalog.toast(t, { ms: 9000 });
    return true;
  }
  // A visitor's compile-only preview (preview.js KPreview.builds): the editor takes edits and Build compiles the file
  // through the guest build (guestBuild), whose view is a kernel that lives only in this page (browserkernel.js), which
  // runs nothing anywhere. Auto is not offered there: every build is a press of Build.
  const guestBuilds = () => !!(window.KPreview && KPreview.builds && KPreview.builds());
  const browserOnly = () => !!window.KBrowserKernel && KBrowserKernel.active();
  // KSettings owns these; the strip's controls and the settings dialog both write through it.
  S.auto = KSettings.get("edit.autoRecompile") && !guestBuilds();   // idle-step automation: default off, opt-in
  S.thenManual = KSettings.get("edit.thenManual");  // the step after a build the person starts too (auto on only)
  let verifyAll = KSettings.get("edit.verifyAll");  // whole-TU proof (default: scoped)
  S.autoN = KSettings.get("edit.idleSeconds");
  let autoTimer = null;
  // The armed after-recompile mode, picked once and re-fired after every clean
  // build while auto is on (armedNow). The launch pane's buttons never write it. `time` forces the plan's
  // bench, `run` forces it off, as their own buttons do.
  const AUTORUN_MODES = UICaps.caps.autorun_modes;
  // The source strip's `then` select (#edAutoRun, studio/kernelscope/docs/LIVE_LOOP.md), stored
  // as lps2 `autorun`. "last" repeats the last GPU action a person started,
  // resolved at each read (armedNow) so consumers see a real verb.
  // "perf" (multi-perf) runs perf.steps in order, "all" (everything) every capture this serve offers (livearmed.js
  // runQueue).
  const ARM_MODES = AUTORUN_MODES.concat(["last", "perf", "all"]);
  // On a shared GPU (boundary.js sharedGpu: the host's one KernelBox for every person) the step is one of these, because
  // a heavier one after every automatic build would load everyone's GPU. A saved heavier choice
  // runs as run there and comes back on a GPU that is not shared, and rerun last repeats only a run or a time.
  const SHARED_STEPS = ["", "last", "run", "time"];
  const sharedNow = () => !!(window.Boundary && Boundary.sharedGpu && Boundary.sharedGpu());
  const stepOffered = (m) => !sharedNow() || SHARED_STEPS.indexOf(m) >= 0;
  const stepNow = () => (stepOffered(S.armed) ? S.armed : "run");
  S.armed = String(KSettings.get("edit.then") || "");
  if (ARM_MODES.indexOf(S.armed) < 0) S.armed = "";
  const lastGpu = () => {
    const v = (window.LaunchPanel && LaunchPanel.lastGpuVerb) ? LaunchPanel.lastGpuVerb() : "";
    return AUTORUN_MODES.indexOf(v) >= 0 ? v : "";
  };
  const resolveArm = (m) => (m !== "last" ? m : stepOffered(lastGpu()) ? lastGpu() : "");
  // On another kernel "rerun last" runs with the panel's current bag (options are per kernel).
  const lastRec = () => (window.LaunchPanel && LaunchPanel.lastGpu) ? LaunchPanel.lastGpu() : null;
  const sameSubject = (rec) => {
    const s = (window.LaunchPanel && LaunchPanel.subject) ? LaunchPanel.subject() : null;
    return !!(rec && rec.subject && s && s.name === rec.subject.name &&
              (!rec.subject.fn || s.fn === rec.subject.fn));
  };
  // The one-shot arm: a verb pressed on an edited source builds first and this
  // build fires it (run/time/profile at compile-done, trace after the proof). It is
  // an object owned by one build: identity decides who may consume it, and a
  // document switch voids it.
  const shotLive = (s) => !!(s && s.docGen === S.DOC.selection);
  // A cpu-only server runs nothing after a build: no arm fires there, whatever the stored choice says.
  const cpuOnlyNow = () => !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
  // The stored step fires only while auto is on: with auto off a build, manual or not, runs nothing
  // after it, whatever the select says. With auto on it follows every automatic build, and a build the person starts
  // (Build, Ctrl/⌘+Enter) only while "also on manual builds" is on (edit.thenManual).
  const stepFires = (auto) => !!S.auto && (auto || !!S.thenManual);
  // A press's one-shot arm is the person's own request and fires either way, but the arm a Build press took from the
  // select (autoStep) is the select's, so either switch turned off mid-build drops it too.
  // ...and on a shared GPU it is one of SHARED_STEPS, as the select's own (a boundary switch while it built).
  const shotNow = (s) => (!shotLive(s) || (s.autoStep && !stepFires(false)) ? ""
    : s.autoStep && !stepOffered(s.mode) ? "run" : s.mode);
  // `auto`: whether the trigger asking is automatic. Left out, it is the build's own origin; a press asks for its own
  // build, which is not (LiveEdit.armedMode(false)), and a GPU switch's re-fire is (liveinline.js fireSassInput).
  const armedNow = (auto = !!S.DOC.operation?.auto) => cpuOnlyNow() ||
    (S.DOC.operation?.pending && S.DOC.operation?.buildOnly) ? ""
    : shotNow(S.DOC.shot) || (stepFires(auto) ? resolveArm(stepNow()) : "");
  // An automatic build chains a CUDA trace while waveform rows are loaded (livebuild.js recompileOnce).
  // Never on a shared GPU (SHARED_STEPS): a trace after every automatic build is a heavy step there.
  const autoTraces = () => Panes.execAvailable(S.API) && !!document.querySelector("#waveGrid tr") && !sharedNow();
  // An automatic build goes exactly the person's idle delay after the last edit, whatever runs after it and on any
  // backend: the page adds no wait of its own. The delay is at least AUTO_MIN_S, the setting's own
  // minimum (settings.js edit.idleSeconds), which this clamp repeats for a value that reaches S.autoN another way.
  const AUTO_MIN_S = KSettings.spec("edit.idleSeconds").min;
  // The default delay, 0.2 s, holds where a newer edit can cancel the build it fires and keep the worker
  // (livebuild.js busyAutoKeepsWorker). An automatic build in a project, or one that starts a GPU operation (an early
  // run, or phase A's own run or profile), could only be cancelled by killing its worker, which cancelStaleAuto skips
  // under STALE_MIN_MS, so a pause in typing would save the half-typed text as a version and run it. After such a
  // build of this document (S.DOC.autoKeepsWorker false) the default waits AUTO_QUIET_MS, the old default, as it did.
  // A delay the person set is always kept.
  const AUTO_QUIET_MS = 500;
  const autoDelayMs = () => {
    const ms = 1000 * Math.max(AUTO_MIN_S, Number(S.autoN) || AUTO_MIN_S);
    return S.DOC.autoKeepsWorker === false && KSettings.isDefault("edit.idleSeconds") ? Math.max(ms, AUTO_QUIET_MS) : ms;
  };
  // how often a due automatic build looks again for the op in flight to end: one frame
  const AUTO_RECHECK_MS = 16;
  // the last edit's instant: the delay counts from it, so a re-arm (auto turned on, the delay changed, a cancel
  // answered) never adds a fresh delay on top of the time already idle
  S.editAt = performance.now();

  // One line each: the action on the face, the mechanics on hover. `navigator` is
  // absent in the node harnesses that load this file.
  const MAC = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform || "");
  const BUILD_KEY = MAC ? "⌘&#9166;" : "Ctrl+Enter";
  // The same key as plain text, for a title: Build's hover names it as the status line under it does.
  const BUILD_KEY_TEXT = MAC ? "⌘⏎" : "Ctrl+Enter";
  const IDLE_HTML = '<span class="ed-idle" title="Build compiles this source into your working copy and refreshes the panes." data-tip="help">' +
    'Ready<span class="ks-helptext ks-keyhint"> · <b>' + BUILD_KEY + '</b> to build</span></span>';

  // An empty serve's blank document builds nothing (no file): the strip says so and Build waits.
  const noKernel = () => !!(window.KSubject && KSubject.none && KSubject.none());
  const NOKERNEL_HTML = '<span class="ed-idle">No kernel open' +
    '<span class="ks-helptext"> · New, or Open projects</span></span>';
  const idleHtml = () => noKernel() ? NOKERNEL_HTML : IDLE_HTML;

  // The idle line's words after the badge: "Build to refresh · Ctrl+Enter" lost its key first in a 1280 footer.
  const DIRTY_HTML = '<span class="badge warn" title="Unbuilt edits: the other panes still show the last build ' +
    'until you build">edited</span><span class="ed-idle ks-helptext ks-keyhint"> · <b>' + BUILD_KEY + '</b> to build</span>';

  const ERR_RE = /\berror\b\s*[:#]|:\s*error\b|^error\b/i;

  function sanitizeName(s) {
    const clean = String(s || "").replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^[_.]+|[_.]+$/g, "");
    return clean || "live";
  }
  // A twin (the reference, opened read-only) cannot change its source but runs like any kernel, so a measurement
  // asks runnable(), a build or an edit editable(): a CUDA trace on demo_saxpy_fma__ref once read "did not start
  // (busy or not ready)".
  function runnable() { return Panes.allowRun() && !S.DOC.imported && !S.DOC.look && !browserOnly(); }
  function editable() {
    if (S.DOC.twin || S.DOC.imported || S.DOC.look) return false;
    return browserOnly() ? KBrowserKernel.editable() : runnable() || guestBuilds();
  }
  // The Source pane's words in a visitor's preview, and in the same demo for a signed-in person who waits for a seat
  // (line.js KLine), whose builds and edits open once they have one
  const PREVIEW_BUILD_TIP = "Build this kernel. In this preview, Build asks you to log in or register first.";
  const LINE_BUILD_TIP = "Build this kernel. Build opens in your own workspace once you have a seat.";
  const PREVIEW_READ_ONLY = "a preview: log in or register to build and edit";
  // ...and where sign-up needs an invite (preview.js byInvite), which offers no registration; the tip adds why
  const INVITE_BUILD_TIP = "Build this kernel. In this preview, Build asks you to log in first.";
  const INVITE_READ_ONLY = "a preview: log in to build and edit";
  // ...and in a compile-only preview, where Build compiles this one file (serve/guest_build.py)
  const GUEST_BUILD_TIP = "Build compiles this one file on the server and shows its SASS. Your source is kept in " +
    "this browser, and the server keeps the result only in memory, for about 15 minutes after its last use.";
  // the refusals of a guest build that a moment's wait may cure (serve/guest_build.py GUEST_BUSY, serve/guests.py,
  // and the door's while the box is busy, studio/cloud door_load.py CODE)
  const GUEST_BUSY = ["guest_busy", "guest_one_at_a_time", "box_busy"];
  // what a visitor reads while their build waits for the compiler to start after an update (serve/guests.py
  // GuestServe.starting), asked once the build has taken GUEST_ASK_MS
  const GUEST_STARTING = "The compiler is starting after an update. Your build runs as soon as it is ready.";
  const GUEST_ASK_MS = 1500;
  // ...and while it waits for the scheduler of its arch, which inline SASS for another arch than the box's loads
  // once (serve/guests.py GuestServe.loading, guest_build.arch_lanes)
  const guestLoading = (arch) =>
    `Loading the ${arch} scheduler${/* not a wait: a note under the build's own ticking clock in the status head. */ "…"}`;
  const GUEST_LOADING_TIP = "Loading this arch's scheduler takes about 5 s, once; later builds are quick.";
  // under a refusal: the SASS on screen is not this press's (newcomer note 1)
  const GUEST_KEPT = "The SASS and the other panes still show the last build.";
  const GUEST_DONE_TIP = "The server compiled this file and keeps the result only in memory, for about 15 minutes " +
    "after its last use. Your source is kept in this browser, and a reload brings your edit back.";
  // a build that made a share link was kept, as that link
  const GUEST_SHARED_TIP = "The server compiled this file and keeps it as the public link you made, until it expires.";
  // the arch picker beside Build in a compile-only preview (paintGuestArch): its first choice is the box's own arch,
  // which the door stamps on the shell (door_preview.py Snapshot.for_box) and a build naming none gets; the pick stays
  // in this browser
  const GUEST_ARCH_TIP = "The GPU arch Build compiles for.";
  const GUEST_ARCH_KEY = "ks:guest-arch";
  // ...and the compiler picker beside it (paintGuestCompiler), with the Compiler card's choices
  const GUEST_COMPILER_TIP = "The compiler and CUDA release of Build's first compile. The CUDA option uses NVRTC " +
    "(faster) for a file without includes or host code, else NVCC, and builds on the pinned release alone. " +
    "Disassembly, parsing and scheduling stay on the pinned release.";
  const GUEST_COMPILER_KEY = "ks:guest-compiler";
  const LINE_READ_ONLY = "an example: building and editing open once you have a seat";
  // Why the source cannot be built or edited here, in a few words for a disabled action ("" when it can).
  function readOnlyWhy() {
    return editable() ? ""
      : browserOnly() ? "a view that lives only in this browser"
      : Panes.preview() ? (window.KLine && KLine.on() ? LINE_READ_ONLY
        : window.KPreview && KPreview.byInvite() ? INVITE_READ_ONLY : PREVIEW_READ_ONLY)
      : S.API === undefined ? "waiting for the serve's first answer"
      : S.API === null ? "the serve has not answered — reload the page once it runs"
      : !S.API.allow_run ? "this serve does not allow builds"
      : S.DOC.look ? "a past state is on screen: Work from here edits it"
      : S.DOC.imported ? "an imported kernel has no source to build"
      : S.DOC.twin ? "the reference is read-only" : "";
  }

  // Both triggers go through the panel, which decides what goes on the wire, after
  // aiming it at the document on screen: a pinned project row is another target.
  const viewerArm = (verb) => {
    if (window.LaunchPanel && LaunchPanel.arm)
      LaunchPanel.arm({ kind: "artifact", name: S.DOC.name,
                        fn: ($("func") && $("func").value) || null },
                      verb, { reveal: false });
  };
  // `trigger` names the button, key or auto-build beside the dispatch clock (docs/DISPATCH_CLOCK.md).
  const build = (trigger) => {
    // a visitor's preview builds nothing, so the press asks them to sign in before the panel aims at anything, unless
    // the preview compiles one file
    if (Panes.preview()) {
      if (guestBuilds()) return guestBuild();
      KPreview.ask();
      return null;
    }
    const t = typeof trigger === "string" ? trigger : "build button";
    if (window.LaunchPanel && LaunchPanel.launch) {
      viewerArm("build");
      return LaunchPanel.launch("build", { trigger: t });
    }
    return buildOwned({ trigger: t });
  };

  // The arch picker beside Build, shown in a compile-only preview alone and filled once: the box's own arch first,
  // whose value "" builds as a body naming no arch does, then each other arch a guest build may name, with the
  // visitor's last pick selected.
  function paintGuestArch() {
    const wrap = $("edGuestArchWrap"), sel = $("edGuestArch");
    if (!wrap || !sel) return;
    wrap.hidden = !guestBuilds();
    if (wrap.hidden) return;
    askGuestReleases();
    paintGuestCompiler();
    if (sel.options.length) return;
    const own = document.documentElement.getAttribute("data-kg-preview-arch") || "";
    sel.add(new Option(own || "this box's arch", ""));
    for (const a of KBrowserKernel.GUEST_ARCHES) if (a !== own) sel.add(new Option(a, a));
    let kept = null;
    try { kept = localStorage.getItem(GUEST_ARCH_KEY); } catch (e) { /* storage off: the box's arch */ }
    if (kept && [...sel.options].some((o) => o.value === kept)) sel.value = kept;
    sel.title = GUEST_ARCH_TIP;
    sel.onchange = () => {
      try { localStorage.setItem(GUEST_ARCH_KEY, sel.value); } catch (e) { /* storage off: kept for this page */ }
    };
  }
  // The guest picker set to `arch` where it offers it (the box's own arch is its first option, ""), as a link opened in
  // the preview builds for its own arch (share.js), without keeping it as the visitor's choice (GUEST_ARCH_KEY): a
  // B200 megakernel's link builds for sm_100a, compile only, whatever the visitor last picked. The next kernel that is
  // not a link's gets the visitor's own pick back. -> whether it was set
  // A link whose arch the picker does not offer (sm_86) builds for the visitor's own pick, as does the next kernel that
  // is not a link's.
  let linkArch = false;
  function ownGuestArch(sel) {
    linkArch = false;
    let kept = null;
    try { kept = localStorage.getItem(GUEST_ARCH_KEY); } catch (err) { /* storage off: the box's arch */ }
    sel.value = kept && [...sel.options].some((o) => o.value === kept) ? kept : "";
  }
  function pickGuestArch(arch) {
    const sel = $("edGuestArch");
    if (!sel || !guestBuilds()) return false;
    paintGuestArch();
    const own = document.documentElement.getAttribute("data-kg-preview-arch") || "";
    const want = arch ? [arch, arch + "a"].map((a) => (a === own ? "" : a))
      .find((a) => [...sel.options].some((o) => o.value === a)) : undefined;
    if (want === undefined) {
      if (linkArch) ownGuestArch(sel);
      return false;
    }
    sel.value = want;
    linkArch = true;
    return true;
  }
  document.addEventListener("kscope:subject", (e) => {
    const d = (e && e.detail) || {};
    if (!linkArch || d.phase !== "ready" || !d.file || (window.KBrowserKernel && d.file === KBrowserKernel.FILE)) return;
    const sel = $("edGuestArch");
    if (sel) ownGuestArch(sel);
  });
  // The CUDA releases a guest build may pick: the serve's live answer once the page has it (askGuestReleases), else the
  // status's cuda_releases, which the door's snapshot keeps as the box that built the preview had them
  // (studio/cloud/preview_build.py STATUS_FIELDS), and which may list an installed release as missing.
  let guestLive = null;
  const guestCudaReleases = () => guestLive || (S.API && S.API.cuda_releases);
  // Ask the serve which releases it has (KBrowserKernel.status) once the guest pickers show, and again every
  // GUEST_RELEASES_RETRY_MS, at most GUEST_RELEASES_TRIES times in all, until it answers them (its first reading takes
  // a few seconds after a start); the picker repaints from the answer. No ask goes while a build runs, whose own wait
  // asks the same (guestBuild): the first is then left to that build, and a later one waits for the next turn.
  const GUEST_RELEASES_RETRY_MS = 4000, GUEST_RELEASES_TRIES = 8;
  let guestAsks = 0;
  function askGuestReleases(again) {
    if ((guestAsks && !again) || guestLive) return;
    guestAsks++;
    const next = () => {
      if (guestAsks < GUEST_RELEASES_TRIES) setTimeout(() => askGuestReleases(true), GUEST_RELEASES_RETRY_MS);
    };
    if (S.busy) {
      if (again) next();
      return;
    }
    KBrowserKernel.status().then((st) => {
      if (st.releases) tookGuestReleases(st.releases);
      else next();
    });
  }
  function tookGuestReleases(cr) {
    guestLive = cr;
    paintGuestCompiler();
  }
  // The compiler picker beside the arch picker: the Compiler card's choices (compilepane.js KCudaPick), from
  // guestCudaReleases. It stays hidden while that lists none, and is filled again only when the list changes; the pick
  // stays in this browser, as the arch's does, unless its release is no longer installed here, when the default
  // (the CUDA option) takes its place.
  let guestReleases = "";
  function paintGuestCompiler() {
    const sel = $("edGuestCompiler"), cr = guestCudaReleases();
    if (!sel || !sel.add || !window.KCudaPick || !cr || JSON.stringify(cr) === guestReleases) return;
    if (!KCudaPick.fill(sel, cr)) return;
    guestReleases = JSON.stringify(cr);
    let kept = null;
    try { kept = localStorage.getItem(GUEST_COMPILER_KEY); } catch (e) { /* storage off: auto */ }
    if (kept && [...sel.options].some((o) => o.value === kept && !o.disabled)) sel.value = kept;
    if (sel.selectedOptions[0] && sel.selectedOptions[0].disabled) sel.value = "auto";
    sel.hidden = false;
    sel.title = GUEST_COMPILER_TIP;
    sel.onchange = () => {
      try { localStorage.setItem(GUEST_COMPILER_KEY, sel.value); } catch (e) { /* storage off: kept for this page */ }
    };
  }
  // The visitor's compiler pick as a guest build's {compiler, cuda}, else null: auto on the pinned release sends
  // neither, so the body is the one a guest build posted before the picker.
  function guestPick() {
    const sel = $("edGuestCompiler"), cr = guestCudaReleases();
    if (!sel || sel.hidden || !sel.value || !window.KCudaPick) return null;
    const pick = KCudaPick.parts(sel.value, cr && cr.pinned);
    return pick.compiler || pick.cuda ? pick : null;
  }

  // The SM picker beside Build for a signed-in person with a GPU: the GPU's name first, which builds
  // for that GPU with the CUDA release that runs on it, then the other arches a guest may pick that this serve compiles
  // for. Another arch is the person's own compile-only setting (Boundary.setCompileOnly, docs/SETTINGS.md "Compile
  // only"), the same one the GPU chip's "Compile only" sets: builds target that arch and nothing runs on a GPU. The
  // GPU's name turns it off. The CUDA picker beside it is this kernel's compiler in its build record (the Compiler
  // card's, CompilePane.setCompiler); it shows while another arch is picked, or while the record names a compiler or
  // release other than the default, and the GPU's name sets it back to the default.
  // help tips, 90 characters at most (tests/test_helptips_ui.py)
  const PERSON_GPU_TIP = "Builds for this GPU with the CUDA release that runs on it. Another SM compiles only.";
  const PERSON_ARCH_TIP = (arch) => "Compile only: builds target " + arch + " and nothing runs. Pick the GPU's name to run.";
  const PERSON_CUDA_TIP = "The CUDA release of this kernel's first compile, as in Execution › Compiler.";
  let personArchKey = "", personReleases = "";
  // compile only as the last paint saw it, the kernel open then, and the kernel a pick beside Build was made on, so
  // that leaving compile only resets that one kernel's compiler once (leftCompileOnly)
  let personCoWas = null, personCoDoc = null, personPickDoc = null;
  // A GPU's name as short as "RTX 5070" or "B200": up to its first word with a digit, so an RTX PRO
  // 6000 Blackwell Server Edition reads "RTX PRO 6000"; the option's hover has the whole name.
  const shortGpuName = (name) => (/^.*?\S*\d\S*(?=\s|$)/.exec(name) || [name])[0];
  // -> {gpu: its shown name, full, others: [arch], co}, or null where no picker shows: in a preview, for a kernel that
  // cannot be built (the drawer may hold the picker, where paintMode's hiding misses it), with no GPU to name, or on a
  // serve that offers this person no compile only
  function personArches() {
    const B = window.Boundary, BK = window.KBrowserKernel;
    if (Panes.preview() || !editable() || !B || !B.compileOnlyOffered || !B.compileOnlyOffered() || !BK) return null;
    const co = B.compileOnly();
    // the GPU a build goes to (a plan's or a project's pin first, Boundary.buildGpu), else this box's one or default
    const gt = (!co && B.buildGpu && B.buildGpu(null, S.DOC.name)) || B.onlyGpu() || B.defaultGpuType();
    if (!gt) return null;
    const own = B.canonArch(B.archOfGpu(gt));
    const can = B.compileArches().map((a) => B.canonArch(a));
    const others = BK.GUEST_ARCHES.filter((a) => a !== own && can.includes(a));
    // an arch the GPU chip's longer list picked stays shown as the one in force
    if (co && !others.includes(co)) others.push(co);
    const name = B.gpuName(gt) || gt;
    return others.length ? { gpu: shortGpuName(name), full: name, others, co } : null;
  }
  function paintPersonArch() {
    const wrap = $("edGuestArchWrap"), sel = $("edGuestArch");
    if (!wrap || !sel || Panes.preview()) return;       // a visitor's picker is paintGuestArch's
    leftCompileOnly();
    const p = personArches();
    const hidden = !p;
    if (wrap.hidden !== hidden) {
      wrap.hidden = hidden;
      if (window.KToolbar && KToolbar.get && KToolbar.get("src")) KToolbar.get("src").relayout();
    }
    if (!p) return;
    const key = JSON.stringify([p.full, p.others]);
    const pending = sel.disabled ? sel.value : null;     // a pick still saving keeps its place through a rebuild
    if (key !== personArchKey) {
      personArchKey = key;
      sel.textContent = "";
      const gpu = new Option(p.gpu, "");
      gpu.title = p.full;
      sel.add(gpu);
      for (const a of p.others) sel.add(new Option(a, a));
    }
    sel.value = pending !== null ? pending : p.co || "";
    sel.title = p.co ? PERSON_ARCH_TIP(p.co) : PERSON_GPU_TIP;
    sel.setAttribute("aria-label", "GPU or SM arch to build for");
    sel.onchange = () => pickPersonArch(sel.value);
    paintPersonCuda(p.co);
  }
  // the open kernel's compiler choice as the picker's value, from its build record, or null while none is loaded
  function personCudaValue() {
    const rec = window.CompilePane && CompilePane.record ? CompilePane.record(S.DOC.name) : null;
    const cr = S.API && S.API.cuda_releases;
    return rec ? KCudaPick.valueOf(rec.build, cr && cr.pinned) : null;
  }
  function paintPersonCuda(co) {
    const sel = $("edGuestCompiler"), cr = S.API && S.API.cuda_releases;
    if (!sel || !sel.add || !window.KCudaPick) return;
    if (cr && JSON.stringify(cr) !== personReleases && KCudaPick.fill(sel, cr)) personReleases = JSON.stringify(cr);
    const value = personCudaValue();
    sel.hidden = !personReleases || (!co && (value || "auto") === "auto");
    if (sel.hidden) return;
    if (value && sel !== document.activeElement) KCudaPick.show(sel, value);
    sel.disabled = !value;
    sel.title = PERSON_CUDA_TIP;
    sel.onchange = () => {
      const why = CompilePane.setCompiler(sel.value);
      if (!why) return;
      setStatus('<span class="badge warn">not changed</span> ' + esc(why), "warn");
      const kept = personCudaValue();
      if (kept) KCudaPick.show(sel, kept);              // the record's choice again, though the select keeps focus
    };
  }
  // Compile only went off, beside Build or in the GPU chip: the kernel it was on for builds with the default compiler on
  // the pinned release again (2026-12-16: back on the GPU's name the CUDA picker goes, reset to the latest). A
  // kernel opened while the setting saved keeps its own compiler.
  function leftCompileOnly() {
    const co = window.Boundary && Boundary.compileOnly ? Boundary.compileOnly() : null;
    const was = personCoWas, doc = personPickDoc || personCoDoc;
    personCoWas = co;
    personCoDoc = co ? S.DOC.name : null;
    if (!was || co || doc !== S.DOC.name) return;
    const cuda = $("edGuestCompiler");
    const shown = cuda && !cuda.hidden ? cuda.value : null;   // a pick still saving counts (cardSet queues its writes)
    if ((personCudaValue() || "auto") === "auto" && (!shown || shown === "auto")) return;
    const why = window.CompilePane && CompilePane.setCompiler ? CompilePane.setCompiler("auto") : "no Compiler card";
    if (why) setStatus('<span class="badge warn">CUDA not reset</span> ' + esc(why), "warn");
  }
  async function pickPersonArch(v) {
    const sel = $("edGuestArch"), focused = document.activeElement === sel;
    sel.disabled = true;
    personPickDoc = S.DOC.name;
    let r;
    try { r = await Boundary.setCompileOnly(v); } finally {
      sel.disabled = false;
      if (focused && document.activeElement === document.body) sel.focus();   // the arrow keys step on from here
    }
    if (r && r.stale) { /* a newer pick saved after this one, and it is the one in force */ }
    else if (!r || !r.ok) setStatus('<span class="badge warn">not changed</span> ' + esc((r && r.error) || "no answer"), "warn");
    // as the GPU chip's Compile only does (boundary_pop.js runsOn): your own Modal GPU gives way, so nothing runs there
    else if (v && Boundary.compileOnly() && Boundary.ownKbox() && window.KboxLink) KboxLink.choose("server");
    paintPersonArch();                                   // leaving compile only resets the compiler (leftCompileOnly)
    personPickDoc = null;
  }

  // A successful guest build makes the browser-only document clean. Compare the current main editor with
  // the example's original document, which stays in the page across builds. Only the guest starter transfers.
  function guestEdit() {
    if (!guestBuilds() || !S.DOC.file || !editable() || S.DOC.multi || !SrcView.isReady() || SrcView.isReadOnly()
        || SrcView.currentKey() !== S.DOC.key("")) return null;
    const subject = KBrowserKernel.subject();
    const text = SrcView.getText();
    if (!window.PersonStore?.fitsGuestEdit?.(subject, text)) return null;
    const original = documentFor(subject + ".json");
    if (!original || original.multi || (!browserOnly() && original !== S.DOC) || text === original.base[""]) return null;
    const editor = SrcView._editor(), pos = editor.getPosition();
    return { subject, text, line: pos.lineNumber, column: pos.column, top: editor.getScrollTop() };
  }

  // The compile-only preview's Build: the editor's main file goes to the guest build (KBrowserKernel.compile), for the
  // arch picked beside Build, and the view it answers becomes the kernel on screen (KBrowserKernel.show), with any text
  // typed while it compiled kept as an unbuilt edit over it. A kernel or a link opened meanwhile keeps the screen. A
  // compile error marks the editor and the strip as a build's does (livestatus.js renderOpError), and a busy compiler
  // says so in its own words.
  async function guestBuild(opts) {
    if (S.busy || !SrcView.isReady() || !S.DOC.file) return null;
    // a kernel of several files (a share link's, share.js) builds only in an account
    if (S.DOC.multi) { KPreview.ask(); return null; }
    const doc = S.DOC, path = doc.paths[0], source = textNow(path);
    if (!source.trim()) {
      setStatus('<span class="badge warn">empty</span> The editor is empty: paste one CUDA file to build.', "warn");
      S.DOC.statusKind = "warn";
      return null;
    }
    KBrowserKernel.keepSource(source);
    // Every link is the same browser-only document, so a link opened while this compiles shows in the address alone.
    const link = KSubject.parseHash(location.hash).share;
    const stillHere = () => S.DOC === doc && KSubject.parseHash(location.hash).share === link;
    S.busy = true;
    paintButtons();
    const tick = T.startTick(opts && opts.share ? "sharing" : "compiling", "", null);
    // A build that waits for the compiler to start, or for the scheduler of the arch it builds for to load, says so
    // under the ticking clock, and its answer takes the line away, from its own kernel's panel even when another
    // kernel is on screen by then. Only this build's ask may say it: a late reply to an earlier build's ask paints
    // nothing. A build naming no arch builds for the box's own, which never loads, and
    // only inline SASS waits for a scheduler, so a plain build never reads that line.
    const run = S.guestRun = {};
    const arch = ($("edGuestArch") && $("edGuestArch").value) || null;
    // a __sass__ token in code, not in a comment or a string, as the serve tells inline SASS (guest_build.inline)
    const code = source.replace(/"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, " ");
    const inline = /\b__sass__\b/.test(code);
    let said = null, waitHtml = null;
    const ask = setTimeout(() => KBrowserKernel.status().then((st) => {
      if (st.releases) tookGuestReleases(st.releases);
      if (S.guestRun !== run || S.DOC !== doc) return;
      waitHtml = st.starting ? '<div class="ed-guest-refused">' + esc(GUEST_STARTING) + "</div>"
        : arch && inline && st.loading.includes(arch)
          ? '<div class="ed-guest-refused" title="' + esc(GUEST_LOADING_TIP) + '" data-tip="help">' +
            esc(guestLoading(arch)) + "</div>"
          : null;
      if (!waitHtml) return;
      setStatusBody(waitHtml);
      said = $("edStatusBody");
    }), GUEST_ASK_MS);
    let got;
    // the forced unroll the visitor picked (app_source.js guestUnroll), which the select shows, auto ("") sending none
    const unroll = (typeof guestUnroll === "function" && guestUnroll()) || null;
    const buildOpts = Object.assign({ unroll }, opts && opts.share ? { share: true, label: opts.label } : {});
    try {
      got = await KBrowserKernel.compile(source, splitMode() === "off" ? "off" : "quick", arch, guestPick(), stillHere,
                                         buildOpts);
    }
    finally {
      clearTimeout(ask); S.guestRun = null; S.busy = false;
      // The clock's "building" line stays on the strip it painted, so a strip that is still this build's is marked:
      // kept off screen as it is, it would come back counting on, and selectDocument draws a marked strip afresh.
      if (stopTick(tick) && doc.statusKind === "busy") doc.statusKind = "clock-stopped";
      paintButtons();
    }
    if (said && said.__html === waitHtml) { said.__html = ""; said.innerHTML = ""; }
    const p = got.reply;
    if (!stillHere()) {
      if (S.DOC === doc && doc.statusKind === "clock-stopped") resetStatusToCurrent();    // on screen, another link
      return p;
    }
    if (p.ok && p.view) {
      SrcView.setMarkers(null);
      setCompileErr(null);
      // The view loads as the kernel that lives only in this page, a document with a model of its own, so the first
      // build from another kernel gives the Source pane's editor that model, and the Editor pane's when it shows the
      // file, and Monaco opens it at line 1, scrolled to the top. An editor that still shows the same text afterwards
      // (show puts back what was typed while it compiled) gets the visitor's caret, selection and scroll back. An
      // Editor pane that showed a library header shows the main file now, since a view holds no library files.
      const keep = SrcView.holdView();
      if (await KBrowserKernel.show(p.view, { editable: true, source: textNow(path) })) {
        if (window.KShare && KShare.markRebuilt) KShare.markRebuilt();
        keep();
      }
      const why = p.split_skipped && p.split_skipped.why;
      setStatus('<span class="badge info" title="' + esc(p.share ? GUEST_SHARED_TIP : GUEST_DONE_TIP) +
        '" data-tip="help">compiled</span>' +
        (p.view.arch ? " for " + esc(p.view.arch) : "") + T.releaseNote(p) +
        (why ? ' <span class="ed-idle" title="' + esc(why) + '">' + esc(why) + ", so each SASS row links to its " +
               "statement</span>" : ""));
      S.DOC.statusKind = "idle";
    } else if (p.stage === "compile") {
      SrcView.setMarkers(T.markersFromStderr(p.stderr));
      setCompileErr(T.compileErrOf(p.stderr), { paths: [path], texts: { [path]: source } });
      T.renderOpError("build", got.status, p);
    } else {
      // a refusal, a compiler busy with other visitors, or the rewriter's or the engine's error in the visitor's own
      // inline SASS (serve/guest_build.py _engine_words, whose codes are not the serve's guest_ ones): the badge on
      // the one-line strip, which would cut the words, and the whole sentence in the panel above it, where a
      // compile's own errors fold. A refusal is no error in the source, so it takes the panel's plain colours
      // (style.css .ed-guest-refused), and an earlier compile's markers go
      const kind = GUEST_BUSY.includes(p.code) ? "warn" : "bad";
      const inSource = p.stage === "inline-sass" && !String(p.code || "").startsWith("guest_");
      // a refusal of a few words may say why on hover (serve/guest_build.py _unprepared's tip)
      const tip = typeof p.tip === "string" && p.tip ? ' title="' + esc(p.tip) + '" data-tip="help"' : "";
      SrcView.setMarkers(null);
      setCompileErr(null);
      setStatusHead('<span class="badge ' + kind + '">' + (kind === "warn" ? "busy" : "not built") + "</span>", kind);
      setStatusBody('<div class="' + (inSource ? "ed-guest-error" : "ed-guest-refused") + '"' + tip + ">" +
                    esc(p.error || "The preview's compiler did not answer.") + "</div>" +
                    '<div class="ed-guest-kept">' + esc(GUEST_KEPT) + "</div>");
      S.DOC.statusKind = kind;
    }
    return p;
  }

  function register() {
    $("edGo").onclick = () => build("build button");
    // [trace] lives in the launch pane; an old strip button keeps working.
    const tb0 = $("edTrace");
    if (tb0 && !(window.LaunchPanel && LaunchPanel.launch)) tb0.onclick = () => runTrace();
    wireAuto();
    wireVerifyAll();
    KSettings.on("edit.splitMode", followSplitMode);
    setStatus(idleHtml()); S.DOC.statusKind = "idle";
    Panes.onStatus(statusLanded);      // from its registration on, so nothing paints while the page's scripts load
    // the SM picker follows the GPU catalog and compile only (Boundary notifies both), and its CUDA picker the record
    if (window.Boundary && Boundary.onCatalog) Boundary.onCatalog(() => { if (S.API) paintPersonArch(); });
    document.addEventListener("kscope:build-record", () => { if (S.API) paintPersonArch(); });
    // the person's settings answered: compile only may be fixed for them, which hides the picker
    document.addEventListener("kscope:server-settings", () => { if (S.API) paintPersonArch(); });
    S.statusRead = Panes.probeStatus().then(() => S.API);
    SrcView.onCtrlEnter(() => build("Ctrl/\u2318-Enter"));
    SrcView.onChange(onModelChange);
    SrcView.onReady(() => {
      fillModels();                      // replay a setKernel that beat Monaco
      if (S.DOC.opened) openFile(S.DOC.opened);
      computeDirty();
    });
  }

  function wireAuto() {
    const cb = $("edAuto"), n = $("edAutoN"), wrap = $("edAutoWrap");
    const ar = $("edAutoRun");
    // "also on manual builds" is a toggle at the select's foot, never a step: a pick of it flips edit.thenManual and
    // puts the step back. It listens before KSettings.bind's listener and stops it, so "manual" is never stored as
    // the step (an unknown value would read as the default, run). A key on the closed select (an arrow, Home, End, a
    // letter) changes the pick at once, so a key that lands on the toggle only puts the step back: the keys move
    // through the steps, and the toggle flips by a pick in the open list or in Settings.
    let byKey = false;
    ar.addEventListener("keydown", (e) => {
      byKey = !e.altKey && (/^(Arrow|Page|Home|End)/.test(e.key) || (e.key.length === 1 && e.key !== " "));
    });
    for (const t of ["keyup", "blur"]) ar.addEventListener(t, () => { byKey = false; });
    ar.addEventListener("change", (e) => {
      if (ar.value !== "manual") return;
      e.stopImmediatePropagation();
      ar.value = stepNow();
      if (!byKey) KSettings.set("edit.thenManual", !S.thenManual);
    });
    KSettings.bind("edit.then", ar);
    KSettings.on("edit.thenManual", (v) => { S.thenManual = !!v; paintLast(); });
    KSettings.on("edit.then", (v) => {
      // the step changes what runs after the build, never when the build goes
      S.armed = ARM_MODES.indexOf(v) >= 0 ? v : ""; paintLast();
    });
    // "rerun last" names what it repeats, disabled until a person started a GPU action here.
    const LAST_WORD = { run: "run", time: "time", trace: "CUDA trace",
                        sass_trace: "SASS trace", profile: "NCU profile", ktime: "Warp timeline",
                        power: "power" };
    function paintLast() {
      const o = ar && ar.querySelector('option[value="last"]');
      if (!o) return;
      // a shared GPU shows only its light steps, and a saved heavier one as run (stepNow); the second separator
      // goes with the chains it stands before
      const shared = sharedNow();
      ar.querySelectorAll("option").forEach((x) => { x.hidden = x.value !== "manual" && !stepOffered(x.value); });
      const allSep = $("edAutoAllSep");
      if (allSep) allSep.hidden = shared;
      const mo = $("edAutoManual");
      if (mo) {
        mo.textContent = (S.thenManual ? "✓ " : "") + "also on manual builds";
        mo.title = (S.thenManual ? "On" : "Off") + ": the step runs after the builds you start (Build, " +
          BUILD_KEY_TEXT + ") too, while auto is on. Pick it to turn it " + (S.thenManual ? "off" : "on");
      }
      if (ar.value !== stepNow()) ar.value = stepNow();
      const qo = ar.querySelector('option[value="perf"]');
      const qs = T.queueSetting ? T.queueSetting().map(m => LAST_WORD[m] || m).join(" → ") : "";
      const qn = T.queueNote ? T.queueNote() : "";
      if (qo) qo.title = (qs ? "Runs " + qs + " in order; stops at the first error"
                             : "No steps: name them in Settings › Multi-perf") + (qn ? "\n" + qn : "");
      const ao = ar.querySelector('option[value="all"]');
      const as = T.queueSetting ? T.queueSetting("all").map(m => LAST_WORD[m] || m).join(" → ") : "";
      const an = T.queueNote ? T.queueNote("all") : "";
      if (ao) ao.title = (as ? "Runs " + as + " in order; stops at the first error" : "This server offers no capture") +
                         (an ? "\n" + an : "");
      const v0 = lastGpu(), v = stepOffered(v0) ? v0 : "";
      // The face stays "rerun last" (a select is as wide as its widest option); the title says which.
      o.disabled = !v0;
      const rec = lastRec();
      const where = !v ? "" : sameSubject(rec) ? " on this kernel"
        : " on the kernel on screen, with its current options (it was started on " +
          ((rec && rec.subject && rec.subject.name) || "another kernel") + ")";
      const heavy = v0 && !v ? "On this shared GPU it repeats only a run or a time; your last GPU action was " +
        LAST_WORD[v0] + ", so nothing runs after a build" : "";
      o.title = v ? "Repeats " + LAST_WORD[v] + ", the last GPU action you started" + where
                  : heavy || "No GPU action started on this page yet";
      // the builds the step follows: the automatic ones, and those the person starts while edit.thenManual is on
      const builds = S.thenManual ? "build" : "automatic build", each = "After each clean " + builds + ": ";
      const sharedWords = shared ? ". This GPU is shared, so the choices are build only, rerun last, run and time" +
        (S.armed !== stepNow() ? "; your saved choice runs as run here" : "") : "";
      ar.title = stepNow() === "last"
        ? (v ? each + LAST_WORD[v] + ", the last GPU action you started" + where
             : heavy ? "Rerun last: " + heavy.charAt(0).toLowerCase() + heavy.slice(1)
             : "Rerun last: no GPU action started on this page yet, so nothing runs after a build")
        : stepNow() === "perf"
        ? (qs ? each + qs + ", in order; stops at the first error (Settings › Multi-perf)"
              : "Multi-perf: no steps yet, so nothing runs after a build (Settings › Multi-perf)") + (qn ? "\n" + qn : "")
        : stepNow() === "all"
        ? (as ? each + as + ", in order; stops at the first error"
              : "Everything: this server offers no capture, so nothing runs after a build") + (an ? "\n" + an : "")
        // one short sentence for the plain step (help tips stay within 90 characters)
        : (S.auto ? "What runs after every clean " + builds + " while auto is on"
                  : "Auto is off, so nothing runs after a build until you turn it on") + sharedWords;
      // Auto off: the step waits for auto, and the face says so first (armedNow fires nothing).
      if (!S.auto && /^(After|Rerun|Multi|Everything)/.test(ar.title))
        ar.title = "Auto is off, so nothing runs after a build. Once auto is on: " +
          ar.title.charAt(0).toLowerCase() + ar.title.slice(1);
    }
    document.addEventListener("kscope:last-gpu", paintLast);
    KSettings.on("perf.steps", paintLast);
    // whether this deployment profiles (NCU) lands with the boundary probe
    document.addEventListener("kscope:boundary-probe", paintLast);
    document.addEventListener("kscope:gpu-shared", paintLast);
    document.addEventListener("kscope:subject", () => setTimeout(paintLast, 0));
    paintLast();
    if (!cb) return;
    KSettings.bind("edit.autoRecompile", cb);
    KSettings.bind("edit.idleSeconds", n);
    const paint = () => wrap.classList.toggle("on", S.auto);
    KSettings.on("edit.autoRecompile", (v) => {
      S.auto = !!v && !guestBuilds(); paint(); paintLast();
      if (S.auto && S.DOC.dirty) armAuto(); else cancelAuto();
      if (!S.auto) cancelSassInput();      // manual stays manual, at once
    });
    KSettings.on("edit.idleSeconds", (v) => {
      S.autoN = v;
      if (S.auto && S.DOC.dirty) armAuto();
      if (S.sassInpTimer) {
        clearTimeout(S.sassInpTimer);
        S.sassInpTimer = setTimeout(fireSassInput, autoDelayMs());
      }
    });
    paint();
  }
  function wireVerifyAll() {
    const cb = $("edVerifyAll"), wrap = $("edVerifyAllWrap");
    if (!cb) return;
    KSettings.bind("edit.verifyAll", cb);
    const paint = () => { if (wrap) wrap.classList.toggle("on", verifyAll); };
    KSettings.on("edit.verifyAll", (v) => { verifyAll = !!v; paint(); });
    paint();
  }

  // Kernel-scoped verify (docs/LIVE_LOOP.md): the whole-TU proof compiles the TU three
  // times and an unrelated kernel's divergence drives salvage. Null means the whole TU.
  function verifyScope() {
    if (verifyAll) return null;
    if (typeof DATA === "undefined" || !DATA || !DATA.functions) return null;
    if (typeof FUNC === "undefined" || !FUNC) return null;
    // a phase-A view of one function still belongs to a build of all of them
    const fns = (DATA.partial && DATA.partial.functions) || DATA.partialFunctions ||
      (DATA.slice && DATA.slice.functions) || Object.keys(DATA.functions);
    if (fns.length < 2 || !DATA.functions[FUNC]) return null;
    return [FUNC];
  }

  // "Split mode" (settings.js edit.splitMode, docs/SETTINGS.md): every build the page starts names the person's mode as
  // its verify (docs/VERIFY_MODES.md), so the serve's default (server.verifyMode) is only for builds that name none, an
  // agent's, and a build of a kernel already built never keeps the mode it was last built in (serve/look_measure.py
  // kept_verify). A quick or off build has no proof to scope to a function, and its phased reply is the finished build
  // itself, shown while it saves (docs/VERIFY_MODES.md "A page's verbatim build paints before it saves"), never a first
  // view of one function or section: so the keys that shape a first view go, with the early run. `phased` stays,
  // because it lets a cancel stop the build at a checkpoint (serve/op_stop.py op_stops) and the page paint the build
  // before its save.
  const splitMode = () => KSettings.get("edit.splitMode");
  function splitModeBody(body) {
    if (body.verify == null) body.verify = splitMode();
    if (body.verify !== "quick" && body.verify !== "off") return body;
    for (const key of ["need_ptx", "fast_function", "fast_sections", "early_run", "verify_kernels"]) delete body[key];
    if (body.split) {
      delete body.split.verify_kernels;
      if (!Object.keys(body.split).length) delete body.split;
    }
    return body;
  }
  // The same for an op whose serve may not take `verify` yet (kernel_new and rebuild before the serve learned it): the
  // key goes only once the serve's GET /api/ops lists it for that op. -> a promise of the body
  async function splitModeBodyFor(op, body) {
    return Panes.opTakes && await Panes.opTakes(op, "verify") ? splitModeBody(body) : body;
  }
  // The setting changed with an editable kernel on screen: build it again in the new mode through the normal build
  // path, after the idle delay, as a build input's change does under auto-build (liveinline.js fireSassInput). The memo
  // keys the mode, so switching back replays the earlier build. Unbuilt edits with auto-build off wait for the person's
  // Build, and a look or a read-only view builds nothing: its proof badge says which mode it was built in.
  let splitFollowTimer = null;
  function followSplitMode() {
    if (splitFollowTimer) clearTimeout(splitFollowTimer);
    splitFollowTimer = setTimeout(function fire() {
      splitFollowTimer = null;
      const shown = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
      if (!editable() || guestBuilds() || !S.DOC.file || !shown || shown.look || shown.file !== S.DOC.file || !shown.data ||
          shown.data.unbuilt) return;
      if (S.busy || (window.FileWatch && FileWatch.queued && FileWatch.queued())) {
        splitFollowTimer = setTimeout(fire, AUTO_RECHECK_MS);
        return;
      }
      // a build since (an agent's go that set it builds before its kinds run) already shows this mode. A manual build's
      // view is a split whose proof waits (its verify_mode, verified false), and full's keeps whole the statements its
      // proof needs whole, so either mode builds the other's view again.
      const have = shown.data.verify_mode === "manual" && shown.data.verified !== true ? "manual"
        : Waveform.splitMode(shown.data);
      if (have === splitMode()) return;
      if (S.DOC.dirty && !S.auto) return;
      const note = '<span class="badge">' + esc(KSettings.spec("edit.splitMode").label) + " " + esc(splitMode()) +
        "</span> ";
      buildOwned(S.auto ? { fromAuto: true, launch: autoBag(), note }
        : { buildOnly: true, trigger: "split mode setting", note });
    }, autoDelayMs());
  }

  // The panel's build bag for an automatic dispatch, or an auto-build would ignore
  // the variant the panel shows. Only while the panel describes an artifact: a
  // pinned project row's bag is that row's.
  function autoBag() {
    const psub = (window.LaunchPanel && LaunchPanel.subject)
      ? LaunchPanel.subject() : null;
    const artifactAimed = !psub || !psub.kind || psub.kind === "artifact";
    return (artifactAimed && window.LaunchPanel && LaunchPanel.paramsOf)
      ? LaunchPanel.paramsOf("build") : undefined;
  }

  // The page's first /api/status read has not answered (S.API undefined): nothing can build yet (editable).
  const statusOut = () => S.API === undefined && !S.DOC.imported && !S.DOC.look;
  function armAuto() {                   // debounce: restarted on every change
    cancelAuto();
    if (!S.auto || !(editable() || statusOut())) return;
    const fire = () => {
      autoTimer = null;
      if (!S.auto || !S.DOC.dirty) {
        if (S.cancelNote && S.cancelNote.t0 === undefined) S.cancelNote = null;   // a running build keeps its own
        document.dispatchEvent(new CustomEvent("kscope:source-mapping-ready"));
        return;
      }
      // An op in flight, or the rebuild the file watch holds for its end (it carries this text and a trigger's
      // steps): the idle delay has passed, so build the moment it ends, checked each frame, rather than drop
      // (typing during a compile is common) or wait a whole further idle delay. An edit meanwhile re-arms. An edit
      // made before the status answered waits for it the same way, and buildOwned builds nothing if it refuses.
      if (S.busy || statusOut() || (window.FileWatch && FileWatch.queued && FileWatch.queued())) {
        autoTimer = setTimeout(fire, AUTO_RECHECK_MS);
        return;
      }
      buildOwned({ fromAuto: true, launch: autoBag() });
      // buildOwned reaches its first tick before any await, so a cancel's note that tick did not take is dropped
      if (S.cancelNote && S.cancelNote.t0 === undefined) S.cancelNote = null;
    };
    autoTimer = setTimeout(fire, Math.max(0, autoDelayMs() - (performance.now() - S.editAt)));
  }
  // A pending auto build stopped before it fired drops the note of a cancel that armed it; the build that
  // fire starts calls this too (recompileOnce), with no timer pending, and keeps it. A note that a running build
  // took (its t0 is set) stays with that build when an edit made meanwhile re-arms the timer or stops it.
  function cancelAuto() {
    if (!autoTimer) return;
    clearTimeout(autoTimer); autoTimer = null;
    if (S.cancelNote && S.cancelNote.t0 === undefined) S.cancelNote = null;
  }

  // SASS inputs: the source text, the compile target arch (boundary.js announces
  // kscope:gpu-changed), and the nvcc build record (kscope:sass-input). With auto
  // on, a change fires the same chain as a source edit, debounced on the same idle
  // knob. A GPU switch that keeps the arch only re-fires the run leg on the new GPU.
  S.sassInpTimer = null;
  S.sassInpPend = null;   // merged burst: { always, runOnSame, label }
  S.sassArchSnap = null;  // resolved arch of the SASS on screen (canonical)

  // An unknown GPU resolves to a distinct token, so a compare fails toward an honest recompile.
  function resolveTargetArch(t) {
    t = t || {};
    if (t.arch) return canonA(t.arch) || String(t.arch);
    if (t.gpu_type) {
      const a = (window.Boundary && Boundary.archOfGpu)
        ? Boundary.archOfGpu(t.gpu_type) : null;
      return a ? (canonA(a) || String(a)) : ("gpu:" + t.gpu_type);
    }
    const own = (S.API && S.API.arch) || S.DOC.arch;
    return own ? (canonA(own) || String(own)) : null;
  }
  // Through the same pairing (archTarget) the dispatch uses, never a second rule.
  function buildArchNow() {
    return resolveTargetArch(archTarget());
  }

  function cancelSassInput() {
    if (S.sassInpTimer) { clearTimeout(S.sassInpTimer); S.sassInpTimer = null; }
    S.sassInpPend = null;
  }
  // `always`: changes the SASS at any arch (nvcc flags); `runOnSame`: a same-arch change still re-runs.
  function sassInputChanged(d) {
    if (!S.auto || !editable()) return;        // manual stays manual
    d = d || {};
    const p = S.sassInpPend ||
      (S.sassInpPend = { always: false, runOnSame: false, label: "" });
    if (d.always) p.always = true;
    if (d.runOnSame) p.runOnSame = true;
    if (d.label) p.label = d.label;
    if (S.sassInpTimer) clearTimeout(S.sassInpTimer);
    S.sassInpTimer = setTimeout(fireSassInput, autoDelayMs());
  }

  // A reply with `inline_sass` compiled the __sass__ blocks into marker loops, so the
  // chain's first leg is POST /api/inline_sass. A refusal stops the run leg: firing on
  // the marker loops would bill a GPU for a kernel nobody wrote.
  S.inlineSassGen = 0;
  // A patch the user cancelled: the armed-step line says so instead of "fix the block".
  S.inlineSassCancelled = -1;

  // `repaint`: the status changed under a loaded page; the open file stays.
  function paintMode(repaint) {
    const ctl = $("edCtl"), hint = $("edHint"), status = $("edStatus");
    const hdr = $("srcHdrCtl");
    // index.html ships Build and both rows visibility:hidden to reserve their space from first paint; clear it either
    // way. Share sits between Build and #edCtl, and unroll after #edCtl, so each hides here on its own for a read-only
    // kernel, even when the drawer holds it; Share itself stays (share.js).
    const preview = Panes.preview(), showBuild = preview || editable();
    for (const el of [$("edGo"), ctl, hdr, $("edUnrollSrcWrap"), status]) {
      if (!el) continue;
      el.style.visibility = "";
      el.style.display = showBuild ? "" : "none";
    }
    if (preview) {
      // A visitor's preview (preview.js): Build and its loop stay where a person finds them, and a press asks the
      // visitor to sign in (LaunchPanel.launch). The source is read-only, and no line says builds are off here.
      hint.style.display = "none"; hint.innerHTML = "";
      const go = $("edGo");
      go.disabled = false;
      go.title = guestBuilds() ? GUEST_BUILD_TIP : window.KLine && KLine.on() ? LINE_BUILD_TIP
        : window.KPreview && KPreview.byInvite() ? INVITE_BUILD_TIP + " " + KPreview.NOT_PUBLIC : PREVIEW_BUILD_TIP;
      go.dataset.tip = "help";
      // a compile-only preview offers no build loop (Auto, its delay and what runs after) and no file watch: every build
      // there is a press of Build, of the editor's one file as it stands, with the forced unroll picked beside it
      for (const id of ["edLoop", "srcWatch"]) if ($(id)) $(id).style.display = guestBuilds() ? "none" : "";
      paintGuestArch();
    } else if (!showBuild) {
      // a kernel that lives only in this page says what it is in its own strip (browserkernel.js)
      hint.style.display = browserOnly() ? "none" : "";
      hint.innerHTML = S.DOC.look
        ? "looking at an earlier state &mdash; read-only. " +
          foldHtml("This is the frozen source of " + esc(String(S.DOC.look).slice(0, 10)) +
            ". Looking builds nothing and writes nothing: your working copy " +
            "and its unbuilt edits are kept as they were. <b>Back to working</b> " +
            "in the state bar returns to them.")
        : S.DOC.twin
        ? esc(S.DOC.twin) + "&rsquo;s reference &mdash; read-only. " +
          foldHtml("Built from the __ref__ and else blocks in " + esc(S.DOC.twin) + "&rsquo;s source. Each build of " +
            esc(S.DOC.twin) + " rebuilds it, so edit " + esc(S.DOC.twin) + " instead: <b>Back to " +
            esc(S.DOC.twin) + "</b>, in the state bar, opens it.")
        : S.DOC.imported && S.DOC.importDsl === "other"
        ? "imported &mdash; its sources are read-only here. " +
          foldHtml("CUDA Explorer views the cubin as its toolchain built it; it never " +
            "edits or rebuilds its sources. Rebuild the cubin and import it again under the " +
            "same subject, and the view follows (the header's <b>follow</b>). " +
            "SASS edits work in the SASS pane's edit mode.") + (S.DOC.importNote ? " " + S.DOC.importNote : "")
        : S.DOC.imported
        ? "imported &mdash; the Python is read-only here. " +
          foldHtml("CUDA Explorer views the cubin the DSL built; it never edits " +
            "or rebuilds the Python. Rebuild with the DSL and import it again under the same " +
            "subject, and the view follows (the header's <b>follow</b>). SASS edits work in the SASS pane's " +
            "edit mode.") + (S.DOC.importNote ? " " + S.DOC.importNote : "")
        : !S.API
        // The fold adds what the face does not say; it used to say the face again.
        ? "The serve has not answered, so this page is read-only. " +
          foldHtml("Reload the page once the serve runs to edit and build this kernel.")
        : "Building and tracing are disabled on this server.";
    } else {
      const gpu = Panes.execAvailable(S.API);
      hint.style.display = gpu ? "none" : "";
      if (!gpu && S.API.execution && S.API.execution.compile_only_arch) {
        const ex = S.API.execution;
        hint.innerHTML = '<span class="badge">compile only &middot; ' +
          esc(ex.compile_only_arch) + '</span> builds, the SASS and the ' +
          'static views work; nothing runs on a GPU. ' +
          foldHtml('Every GPU verb refuses: ' + esc(ex.configured_why || "") + '. ' + (personArches()
            ? 'Pick the GPU&rsquo;s name beside Build, or turn it off in the GPU chip&rsquo;s popover (header, right), ' +
              'to run again.'
            : 'Turn it off in the GPU chip&rsquo;s popover (header, right).'));
      } else if (!gpu && S.API.execution) {
        // No row: the header's GPU chip already says "no GPU", what still works and the why with the operator's
        // recipe (boundary.js), and the Execution pane says it again under its verbs (polish 10-16: three times).
        hint.style.display = "none";
        hint.innerHTML = "";
      } else if (!gpu) {
        hint.innerHTML = '<span class="badge">GPU unavailable</span> ' +
          'editing and builds work; run and trace are off. ' +
          foldHtml('They come back once the server can see an NVIDIA GPU; ' +
            'the SASS and CPU-only verification work meanwhile.');
      }
      paintPersonArch();
      paintButtons();
    }
    if (S.DOC.opened && !repaint) openFile(S.DOC.opened);    // re-apply read-only now that we know
  }

  // What Build compiles and what it makes, so a person knows what would happen before trying a compilation; a
  // project build saves its files first (livebuild.js project_build).
  function buildTitle() {
    if (noKernel()) return "Open or create a kernel first";
    const cur = window.KSubject ? KSubject.current() : null;
    const proj = !!(cur && cur.project && cur.project !== "scratch");
    // a version's id hashes its source and its build (versions.py version_descriptor): a comment is a change too
    return (proj ? "Save the project files, then compile " : "Compile ") + "this editor's source" +
      (S.DOC.dirty ? ", your unbuilt edits included," : "") + " into your working copy (" + BUILD_KEY_TEXT + "). " +
      "Any change makes a new version; an earlier version's exact source makes that version your " +
      "working copy again.";
  }
  function paintButtons() {
    if (T.busySync) T.busySync();          // every busy flip repaints here: the page's busy chip follows
    if (typeof window !== "undefined") window.LaunchPanel?.paintBusy?.();
    if (!editable()) return;
    const go = $("edGo");
    const off = S.busy || noKernel();
    // A disabled button loses the focus to the page body, so for the build the focus rests on the pane's header (the
    // focus rule), and Build takes it back when it wakes, unless the person moved it meanwhile. Its help tip, already
    // read, stays shut.
    const held = off && document.activeElement === go;
    if (held) S.goFocus = true;
    go.disabled = off;
    if (held && window.KFocus) KFocus.rest(go.closest("h2") || go.parentElement);
    if (!off && S.goFocus) {
      S.goFocus = false;
      const at = document.activeElement;
      if (!at || at === document.body || (at.dataset?.focusRest != null && at.contains(go))) {
        go.focus({preventScroll: true});
        window.KTooltips?.hide?.();
      }
    }
    go.title = guestBuilds() ? GUEST_BUILD_TIP : buildTitle();
    go.dataset.tip = "help";
    const tb = $("edTrace");
    const gpu = Panes.execAvailable(S.API);
    // The launch tab's verb row owns [trace]; this pane only paints one of its own.
    if (!tb || tb.closest("#launchBody") || tb.classList.contains("lx-verb")) return;
    tb.disabled = S.busy || !gpu;
    tb.title = !gpu
      ? (S.API.execution
          ? "the KernelBox MCP execution boundary is not configured — " +
            "/api/trace executes the kernel on a remote GPU through it " +
            "(see the boundary chip in the header)"
          : "no GPU visible on the server — /api/trace executes the kernel on the GPU")
      : "run the CUDA trace for this name on a KernelBox-MCP GPU (per-run " +
        "GPU pick in the adjacent dropdown) and refresh the CUDA trace tab. " +
        "The response names the runner + the ACTUAL GPU that executed." +
        (recompiled.has(S.DOC.name) ? ""
          : " Traces the LAST RECOMPILED source for this name — recompile first if it is new.");
  }

  // Called by app.js on every artifact (re)load, before the source render.
  function setKernel(data, file, meta, look, deferOutcome = false) {
    const previous = S.DOC, wasLook = previous.look, nextLook = look || null;
    // paintMode drew the shown document's import mode; `doc` below may be another document, or this one rewritten.
    const wasImport = importMode(previous);
    const multi = !!(data.files && data.files.length > 1);
    const paths = multi ? data.files.map(f => f.path) : [""];
    const fill = {};
    if (multi) data.files.forEach(f => {fill[f.path] = f.orig_source || "";});
    else fill[""] = (data.files?.[0]?.orig_source ?? data.orig_source) || "";
    const source = window.AppLive?.artifactIdentity?.() || data;
    const operation = previous.operation;
    const owned = operation?.accepted?.data === source && operation.accepted.file === file && documentCurrent(operation);
    // The kernel in another shape than its document last showed it (the one on screen, under this name or the name its
    // own build forked it to, or the one kept for this file): one file that comes back as files (go's add, pairloop.js
    // addFiles), files that come back as one (a build that no longer reads a header), or a file more. Each file new to
    // the shape starts from the build's text, whatever model an earlier shape left under its key. The main file, when
    // its key changed, carries the person's unsaved edit: its text in the old shape when that differs from what this
    // build was sent (its own artifact), or from the old base (any other), even an undo back to an older text. A look
    // never builds, so never reshapes. (Read here, before `doc`, which may be `kept`, takes the new file list and base.)
    // The kernel that lives only in this page (browserkernel.js) is the view it was shown last, a link's or a guest
    // build's, so each load starts its files from that view's text, whatever an earlier view or edit left in their
    // models: its show() puts an edit back on top.
    const fromView = !!window.KBrowserKernel && file === KBrowserKernel.FILE;
    const kept = wasLook || nextLook || fromView ? null
      : previous.file === file || owned ? previous : documents.get(file) || null;
    const reshaped = !!kept && !kept.look && kept.paths.join("\0") !== paths.join("\0") && !!kept.main &&
      kept.main === (data.files?.[0]?.path || null);
    // (a project-only file joining the build is no leftover: its tab and model are live, typing and undo included)
    const fresh = reshaped ? paths.filter(p => !kept.paths.includes(p) && !(p in kept.extras)) : [];
    const sent = owned && operation.snapshot?.paths?.join("\0") === kept?.paths.join("\0") ? operation.snapshot.texts
      : kept?.base;
    const was = fresh.includes(paths[0]) && SrcView.isReady() ? SrcView.textOf(kept.key(kept.paths[0])) : null;
    const carry = was != null && was !== sent?.[kept.paths[0]] ? was : null;
    const epoch = window.AppLive?.workingArtifactEpoch?.() || 0;
    // go's add reshapes the kernel with its own build (livebuild.js opts.add): the document stays this one, so the build
    // is judged on the files it now holds (livebuild.js) rather than read as a newer edit
    const same = (file === previous.file || owned) && nextLook === wasLook &&
      (paths.join("\0") === previous.paths.join("\0") || (owned && !!operation.add && reshaped));
    const doc = same ? previous : nextLook ? documentOwner(file, nextLook)
      : documents.get(file) || documentOwner(file);
    const oldBase = doc.base;
    const syncFrom = same || (wasLook && !nextLook && S.workingDocument === doc) ? oldBase : null;
    const reloaded = same && !owned && (doc.source !== source || doc.epoch !== epoch);
    if (!same || reloaded) {
      cancelAuto(); cancelSassInput(); doc.selection = ++selectionSequence;
      if (reloaded) stopTick(); else selectDocument(doc);
    }
    doc.source = source; doc.epoch = epoch;
    if (owned) operation.accepted = null;
    if (same && previous.file && previous.file !== file && SrcView.isReady()) {
      SrcView.renameDoc(previous.file, file); rekeyDocBase(previous.file, file);
      documents.delete(previous.file);
    }
    doc.file = file; doc.look = nextLook; doc.paths = paths; doc.base = fill; doc.multi = multi;
    doc.imported = data.origin === "import";
    // a reference twin (app_nav.js twinOfFile): its kernel's builds make it, and the serve's recompile refuses it
    doc.twin = window.AppLive?.twinKernel?.(file) || null;
    doc.importDsl = doc.imported ? (data.import?.dsl || null) : null;
    // why this server's ptxas does not vouch for the imported cubin, when it does not (importview.js)
    doc.importNote = doc.imported && window.KImport ? KImport.verdictNoteHtml(data) : "";
    doc.arch = data.arch || S.API?.arch || null;
    doc.main = data.files?.[0]?.path || null;
    if (!nextLook) {S.workingDocument = doc; keepDocument(file, doc);}
    S.sassArchSnap = doc.arch ? canonA(doc.arch) || String(doc.arch) : null;
    $("srcPane")?.classList.add("src-has-kernel");
    const wrap = $("edVerifyAllWrap");
    // the build's functions: a phase-A view of one function still belongs to a build of all of them
    const built = (data.partial && data.partial.functions) || data.partialFunctions ||
      (data.slice && data.slice.functions) || Object.keys(data.functions || {});
    if (wrap) wrap.style.display = built.length >= 2 ? "" : "none";
    if (SrcView.isReady()) paths.forEach(p => {
      const modelKey = S.DOC.key(p), text = SrcView.textOf(modelKey);
      if (fresh.includes(p)) {
        // the build's text is the base, and the carried edit is an edit on top of it
        if (text == null) SrcView.ensure(modelKey, fill[p]); else SrcView.syncClean(modelKey, fill[p], { now: true });
        if (p === paths[0] && carry != null && carry !== fill[p]) SrcView.setTextFor(modelKey, carry);
        delete doc.documentBase[modelKey];
      }
      else if (text == null) {
        SrcView.ensure(modelKey, fill[p]);
        delete doc.documentBase[modelKey];
      }
      else if ((fromView || syncFrom) && text !== fill[p] &&
               SrcView.syncClean(modelKey, fill[p], fromView ? { now: true } : { text: syncFrom[p] }).ok)
        delete doc.documentBase[modelKey];
    });
    const base = String(file || "").replace(/\.json$/, "");
    // The compiled artifact has no source-view workspace marker. Its saved target still owns
    // this name, including on the first build and when reopening a compiled workspace.
    const project = window.AppLive?.tips?.projectOf?.(window.KSubject?.current?.()?.project);
    const workspaceTarget = project?.targets?.some(t => t.workspace && t.artifact_name === base);
    doc.name = data.workspace || workspaceTarget || meta?.live || recompiled.has(base) || /_live$/.test(base) || doc.imported || nextLook
      ? base : base + "_live";
    computeDirty();
    // A new look or import mode, or a document that swapped in its own status line, still styled for the mode it was
    // last painted in. The file stays: renderActiveOrig (app_load.js) reopens it right after this with the new
    // kernel's files, and reopening it here, under the old kernel's file list, would sync an imported file's text
    // over a CUDA model of the same path.
    if ((nextLook !== wasLook || wasImport !== importMode(doc) || doc !== previous) && S.API !== undefined) paintMode(true);
    if (editable()) paintButtons();
    // A working reentry retires the cached build's strip only after its operation loses ownership.
    // Frozen looks and a current operation keep their working status.
    const staleBusy = doc !== previous && !wasLook && !nextLook && doc.statusKind === "busy" &&
      doc.operation && !documentCurrent(doc.operation);
    if (reloaded || staleBusy) resetStatusToCurrent();
    if (!nextLook && doc.outcome && !deferOutcome) restoreOutcome(doc);
  }

  function restoreOutcome(doc, selection = doc.selection, operation = doc.operation, outcome = doc.outcome) {
    if (S.DOC !== doc || doc.look || doc.selection !== selection || doc.outcome !== outcome || !outcome) return;
    doc.outcome = null;
    // A build started by another ready listener supersedes the saved verdict.
    if (doc.operation !== operation) return;
    applyOutcome(outcome, true);
  }

  function fillModels() {                // SrcView-ready replay of setKernel
    if (!S.DOC.file || !SrcView.isReady()) return;
    S.DOC.paths.forEach(p => {
      if (SrcView.textOf(S.DOC.key(p)) == null) {
        SrcView.ensure(S.DOC.key(p), S.DOC.base[p]); delete S.DOC.documentBase[S.DOC.key(p)];
      }
    });
  }

  // Clean models follow a moved doc; unsaved typing is never replaced.
  function setProjectFiles(ctx) {
    const old = S.DOC.extras;
    S.DOC.extras = Object.create(null); S.DOC.extraContext = null;
    if (ctx && ctx.files && ctx.pid) {
      S.DOC.extraContext = { pid: ctx.pid, tid: ctx.tid || null,
                    ns: (typeof ctx.ns === "number") ? ctx.ns : null };
      Object.keys(ctx.files).forEach((p) => {
        S.DOC.extras[p] = String(ctx.files[p] == null ? "" : ctx.files[p]);
        if (SrcView.isReady() && S.DOC.file) {
          const k = S.DOC.key(p), cur = SrcView.textOf(k);
          if (cur != null && cur !== S.DOC.extras[p]) SrcView.syncClean(k, S.DOC.extras[p], { text: old[p] });
        }
      });
    }
    computeDirty();
  }

  // Save edited project-only files into the project doc: load fresh, three-way
  // check per file, save guarded by expect_updated_ns. A refusal renders and
  // returns false. `L` carries the press's cancel id.
  async function saveExtraFiles(paths, L) {
    const held = S.DOC, selection = held.selection, ctx = held.extraContext;
    if (!ctx?.pid) return false;
    const current = () => S.DOC === held && !S.DOC.look && S.DOC.selection === selection;
    const posted = Object.create(null), base = held.extras;
    for (const rel of paths) {
      const text = SrcView.textOf(held.key(rel));
      if (text != null) posted[rel] = text;
    }
    let p;
    try { p = await cfPost("project_load", {id: ctx.pid}); }
    catch (e) { if (current()) renderUnreachable(); return false; }
    if (!current()) return false;
    if (!p?.ok || !p.project) {
      setStatus('<span class="badge bad">project edit not saved</span> could not load project ' +
        esc(ctx.pid) + ": " + esc(p?.error || "no reply"), "bad");
      held.statusKind = "bad";
      return false;
    }
    const doc = p.project, conflicts = [];
    let wrote = false;
    for (const [rel, text] of Object.entries(posted)) {
      const content = doc.files?.[rel]?.content;
      if (content == null) conflicts.push(rel + " (removed from the project)");
      else if (content === text) continue;
      else if (content !== base[rel]) conflicts.push(rel);
      else {doc.files[rel] = {content: text}; wrote = true;}
    }
    if (conflicts.length) {
      setStatus('<span class="badge bad">project conflict</span> ' + esc(conflicts.join(", ")) +
        " changed in the project document since this tab loaded — your edit is based on older content " +
        "(the document is never clobbered).", "bad");
      held.statusKind = "bad";
      conflictRecovery(conflicts.map(c => c.split(" ")[0]));
      return false;
    }
    if (wrote) {
      const req = Panes.withCancelId({id: ctx.pid, project: doc}, L);
      if (typeof doc.updated_ns === "number") req.expect_updated_ns = doc.updated_ns;
      let q;
      try { q = await cfPost("project_save", req); }
      catch (e) { if (current()) renderUnreachable(); return false; }
      if (!q?.ok) {
        if (current()) {
          setStatus('<span class="badge bad">project edit not saved</span> ' + esc(q?.error || "no reply") +
            (q?.stage === "conflict" ? " — the document moved while saving; reopen and re-apply" : ""), "bad");
          held.statusKind = "bad";
        }
        return false;
      }
      if (held.extraContext?.pid === ctx.pid && typeof q.updated_ns === "number")
        held.extraContext.ns = q.updated_ns;
      document.dispatchEvent(new CustomEvent("kscope:project-built", {detail: {project: ctx.pid}}));
    }
    // Persisted bytes rebase their owner even if the selection changed after the POST.
    Object.assign(held.extras, posted);
    if (!current()) return false;
    computeDirty();
    return true;
  }

  // Imported artifacts' files say their language (python, cuda or plaintext); everything else is CUDA.
  function langOf(fd) {
    const l = fd && fd.lang;
    return l === "python" || l === "plaintext" ? l : "cuda";
  }
  const readOnlyFile = (fd) => S.DOC.imported || S.DOC.look || fd.read_only || fd.library;
  // The text a file tab opens and its options for SrcView.open, before any model holds it.
  function fileText(fd) {
    // One read-only model per display path, never an edit base.
    if (readOnlyFile(fd)) return { text: fd.orig_source || "", opts: { readOnly: true, language: langOf(fd) } };
    // A project-only file's base is the doc content; the artifact does not carry it.
    if (fd.extra) {
      return { text: S.DOC.extras[fd.path] != null ? S.DOC.extras[fd.path] : (fd.orig_source || ""),
               opts: { readOnly: !editable() } };
    }
    const p = S.DOC.multi ? fd.path : "";
    return { text: S.DOC.base[p] != null ? S.DOC.base[p] : (fd.orig_source || ""), opts: { readOnly: !editable() } };
  }
  // The model a file tab opens: {key, text, opts} for SrcView.open, or null before Monaco or a document. The Editor pane
  // (editorpane.js) opens the same model, so both panes edit one text.
  function fileModel(fd) {
    if (!fd || !window.SrcView || !SrcView.isReady() || !S.DOC.file) return null;
    const { text, opts } = fileText(fd);
    if (readOnlyFile(fd)) {
      // It follows the file's text: a followed rebuild, and a library header's text that came after its model or that
      // another build read differently.
      const k = fd.library ? S.DOC.key("lib::" + fd.path) : S.DOC.key(fd.path);
      const had = SrcView.textOf(k);
      if (had != null && had !== text) SrcView.syncClean(k, text, { now: true });
      return { key: k, text, opts };
    }
    if (fd.extra) return { key: S.DOC.key(fd.path), text, opts };
    const p = S.DOC.multi ? fd.path : "";
    if (SrcView.textOf(S.DOC.key(p)) == null) delete S.DOC.documentBase[S.DOC.key(p)];
    return { key: S.DOC.key(p), text, opts };
  }
  function openFile(fd) {
    S.DOC.opened = fd;
    // Before Monaco is ready the Source pane shows the text in its early view, and Monaco takes over (srcearly.js).
    if (fd && window.SrcView && SrcView.showEarly && !SrcView.isReady() && S.DOC.file) {
      const { text, opts } = fileText(fd);
      SrcView.showEarly(text, opts);
    }
    const f = fileModel(fd);
    if (!f) return;
    SrcView.open(f.key, f.text, f.opts);
    // the document or its editability may have changed under the Editor pane's file too
    if (window.EditorPane) EditorPane.refresh();
    if (window.DiffPane) DiffPane.refresh();
  }

  // The key of the model ensureModel opens for appPath, without making it: two paths that open one model (in a
  // one-file document every path but an extra's is its source) have one key, so the file watch can keep one source
  // row per model (docs/FILE_WATCH.md). Null for a library tab or unknown path.
  function modelKey(appPath) {
    if (!S.DOC.file || S.DOC.look) return null;
    if (S.DOC.extras[appPath] != null) return S.DOC.key(appPath);
    if (S.DOC.multi && S.DOC.paths.indexOf(appPath) < 0) return null;
    return S.DOC.key(S.DOC.multi ? appPath : "");
  }
  // The file-watch seam (docs/FILE_WATCH.md §4): ensure a tab's model exists, filled
  // as openFile would, without switching to it. Null for a library tab or unknown path.
  function ensureModel(appPath) {
    if (!SrcView.isReady()) return null;
    const k = modelKey(appPath);
    if (k == null) return null;
    const p = S.DOC.multi ? appPath : "";
    const text = S.DOC.extras[appPath] != null ? S.DOC.extras[appPath] : (S.DOC.base[p] != null) ? S.DOC.base[p] : "";
    if (SrcView.textOf(k) == null) { delete S.DOC.documentBase[k]; SrcView.ensure(k, text); }
    return k;
  }

  // A document file as the editor holds it, else its base text.
  function textNow(p) {
    const t = SrcView.textOf(S.DOC.key(p));
    return (t != null) ? t : (S.DOC.base[p] || "");
  }
  function editorTexts() {
    const texts = {};
    S.DOC.paths.forEach((p) => { texts[p] = textNow(p); });
    return texts;
  }

  function isFileDirty(appPath) {        // appPath = app.js FILES[].path
    if (!SrcView.isReady() || !S.DOC.file) return false;
    if (S.DOC.extras[appPath] != null) {        // project-only tab, own base
      const t = SrcView.textOf(S.DOC.key(appPath));
      return t != null && t !== S.DOC.extras[appPath];
    }
    const p = S.DOC.multi ? appPath : "";
    if (S.DOC.multi && S.DOC.paths.indexOf(p) < 0) return false;   // library tab: never dirty
    const t = SrcView.textOf(S.DOC.key(p));
    return t != null && t !== S.DOC.base[p];
  }
  function dirtyExtras() {
    if (!SrcView.isReady() || !S.DOC.file) return [];
    return Object.keys(S.DOC.extras).filter(p => {
      const t = SrcView.textOf(S.DOC.key(p));
      return t != null && t !== S.DOC.extras[p];
    });
  }
  // While this text holds its build's compile error, the panes' "from the last build" chip would sit beside the
  // sentence that the edit doesn't compile, so src-broken drops it (style.css). Typing after the error clears it.
  function paintBroken() {
    const ce = window.LiveEdit?.compileError?.();
    document.body.classList.toggle("src-broken", !!ce && !ce.sourceChanged);
  }
  function computeDirty() {
    const d = SrcView.isReady() && !!S.DOC.file && (S.DOC.paths.some(p => {
      const t = SrcView.textOf(S.DOC.key(p));
      return t != null && t !== S.DOC.base[p];
    }) || dirtyExtras().length > 0);
    document.body.classList.toggle("src-dirty", d);
    paintBroken();
    $("edGo").classList.toggle("ed-dirty", d);
    if (d !== S.DOC.dirty) {
      S.DOC.dirty = d;
      if (editable()) $("edGo").title = buildTitle();
      // A build refused saved_during_build keeps its line and its button through the save landing in the editor,
      // which is often the edit that makes the document dirty (livestatus.js renderSavedDuringBuild).
      if (!S.busy && S.DOC.statusKind !== "saved") {
        if (S.DOC.dirty) { setStatus(DIRTY_HTML, "warn"); S.DOC.statusKind = "dirty"; }
        else if (S.DOC.statusKind === "dirty") { setStatus(IDLE_HTML); S.DOC.statusKind = "idle"; }
      }
      dirtyCbs.forEach(f => { try { f(S.DOC.dirty); } catch (e) { /* cb error */ } });
    }
  }
  // A stale automatic build (the user typed again mid-build) is cancelled once,
  // when the setting says so: never a manual build. A cancel that kills the worker
  // also skips builds under STALE_MIN_MS, where restarting the worker costs more than
  // the cancel saves; one that keeps it (S.busyAutoKeepsWorker) saves the rest of any build.
  const STALE_MIN_MS = 2500;
  function cancelStaleAuto() {
    if (!S.busy || !S.busyAuto || S.staleCancelSent) return;
    // Only for the artifact being built: after a switch, A's build stays useful for A.
    if (!S.busyAutoName || S.busyAutoName !== S.DOC.name) return;
    if (!KSettings.get("edit.cancelStaleAuto")) return;
    const last = rcHistory()[S.busyAutoName];
    if (!S.busyAutoKeepsWorker && typeof last === "number" && last < STALE_MIN_MS) return;
    S.staleCancelSent = true;
    setStatusHead(KElapsed.wait('cancelling the stale automatic build ' +
      '<span class="ed-idle">(you edited again; the idle timer rebuilds)</span>', S.tickStartedAt));
    fetch("api/cancel", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: S.busyAutoName, grace: 2 })
    }).catch(() => {});             // the op's own outcome renders either way
  }
  // The text is back to what its last build compiled (an undo of a typo, say). No build comes for a clean editor, so a
  // compile error of other text would stay on screen describing nothing: it goes, with its markers and its status
  // line. An error of this very text stays, and so does an inline SASS error, whose pane shows the unpatched rows.
  // Only this document's markers go (another kernel's current error keeps its own), and the status line only while it
  // is still the one the error set: a newer failure ("GPU unavailable") stays.
  function liftOutdatedError() {
    const ce = S.DOC.compileError;
    if (!ce || ce.kind === "inline-sass" || !T.outcomeStaleWhy(S.DOC.compileErrorSource, true)) return;
    SrcView.clearMarkersOf(S.DOC.file + "::");
    const own = S.DOC.statusSeq === S.DOC.compileErrorStatusSeq;
    setCompileErr(null);
    if (S.DOC.statusKind === "bad" && own) resetStatusToCurrent();
  }
  function onModelChange(k) {
    if (!S.DOC.file || typeof k !== "string") return;
    if (k.indexOf(S.DOC.file + "::") !== 0 || k.indexOf("::lib::") >= 0) return;
    const was = S.DOC.dirty;
    computeDirty();
    if (S.DOC.dirty) { S.editAt = performance.now(); cancelStaleAuto(); armAuto(); } else { cancelAuto(); liftOutdatedError(); }
    if (guestBuilds()) KBrowserKernel.keepSource(textNow(S.DOC.paths[0]));
    // Per-tab dirty dots follow every keystroke, not only transitions.
    if (S.DOC.dirty === was) dirtyCbs.forEach(f => { try { f(S.DOC.dirty); } catch (e) { /* cb */ } });
  }

  // The strip has a one-line head (repainted by the 100 ms tick) and a body
  // (stderr details) that the tick never touches, so an error does not flicker
  // across a recompile; byte-identical content is skipped.
  function _statusChildren() {
    const el = $("edStatus");
    let head = document.getElementById("edStatusHead");
    if (!head || head.parentNode !== el) {
      el.textContent = "";
      head = document.createElement("span");
      head.id = "edStatusHead";
      head.tabIndex = 0;
      el.appendChild(head);
    }
    let body = document.getElementById("edStatusBody");
    if (!body) {
      body = document.createElement("div");
      body.id = "edStatusBody";
      // The tall details fold below the code (after #mon) so an error never pushes the editor down.
      const mon = document.getElementById("mon");
      if (mon && mon.insertAdjacentElement) mon.insertAdjacentElement("afterend", body);
      else el.appendChild(body);
    }
    return { el, head, body };
  }

  S.tickNote = "";
  // A cancel's reply for the build it sent again to show above its busy line ({html, doc}, and t0 once that build's
  // first tick takes it; livestatus.js startTick).
  S.cancelNote = null;
  // The lane we are queued behind ({lane, op, name}), for a second cancel; null when nothing is ahead.
  S.tickBlocker = null;
  // The artifact the current strip belongs to: "cancel everything ahead" is asked in its terms.
  S.tickSubject = null;
  S.tickProbe = null;
  S.tickGen = 0;                 // one probe generation per tick

  // POST /api/cancel: a background split+verify stops at a checkpoint (the warm
  // worker survives); anything else is killed server-side. Global for the strip's
  // inline onclick.
  window.KScopeCancel = function (el) {
    const name = el && el.dataset ? el.dataset.n : null;
    const scope = (el && el.dataset && el.dataset.scope) || "mine";
    if (name) {
      // "mine" keys on the bare name, so only a non-default scope needs its own key.
      // Inlined: tests/test_inline_sass_cancel_ui.py lifts these functions one by one.
      cancelSent.add(scope === "mine" ? String(name)
                                      : String(name) + "|" + scope);
      if (el) KElapsed.show(el, "cancelling…", true, performance.now());
      const body = { name: name };
      if (scope !== "mine") body.scope = scope;
      fetch("api/cancel", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      }).then((r) => r.json(), () => null)
        .then((p) => cancelAnswered(el, p), () => cancelAnswered(el, null))
        .catch(() => {});
    }
    return false;
  };
  // A running op paints its own end over a sent cancel, but a busy line is the answer to a
  // request the serve already refused, and nothing else replaces it. While the clicked link is
  // still on that line, the cancel's reply does, and an auto build sends the refused edit again.
  function cancelAnswered(el, p) {
    const strip = typeof document !== "undefined" && document.getElementById("edStatus");
    const badge = strip && strip.querySelector(".badge");
    if (!el || !el.isConnected || !strip || !strip.contains(el) ||
        !badge || badge.textContent !== "busy") return;
    const row = p && (p.cancelled_op ? p : (p.cancelled || []).find((r) => r && r.cancelled_op));
    const what = esc((row && row.cancelled_op) || "the operation ahead");
    const gpu = (p && (p.batches_cancelled || []).length) ||
      (p && (p.cancelled || []).some((r) => r && (r.batches_cancelled || []).length));
    const mode = p && p.mode;
    let html;
    const kept = p && (p.not_cancelled || []).length;
    if (!p || p.ok !== true)
      html = '<span class="badge bad">cancel failed</span> ' + esc((p && p.error) || "the server did not answer");
    else if (kept && mode === "idle")
      html = '<span class="badge warn">not cancelled</span> another caller\'s work is ahead';
    else if (mode === "stopping")
      html = '<span class="badge warn">stopping</span> ' + what + " stops at its next checkpoint";
    else if (mode === "idle" || mode === "raced" || mode === "no_such_lane")
      html = '<span class="badge warn">nothing to cancel</span> the operation ahead had ended';
    else
      html = '<span class="badge warn">cancelled</span> ' + what + (gpu ? " and its GPU job" : "");
    const again = !!(p && p.ok === true && mode !== "stopping" && !(kept && mode === "idle") &&
                     S.auto && S.DOC.dirty);
    setStatus(html + (again ? " · building your edit"
                     : S.DOC.dirty && p && p.ok === true && !kept ? " · press Build to build your edit" : ""), "warn");
    S.DOC.statusKind = "warn";
    if (again) {
      // The rebuild's line replaces this one at once, so the rebuild shows these words above its line.
      armAuto();                                  // after it: armAuto's cancelAuto drops an older note
      if (autoTimer) S.cancelNote = { html, doc: S.DOC };
    }
  }

  // A terminal outcome belongs to the document and the exact text it was POSTed
  // for; verdicts and markers about that text are stale-gated.

  // verify.mode manual: the parked verification this pane owns; a new build supersedes it server-side.

  // Fire the armed mode with the launch panel's bag and refusals; every skip is a
  // sentence. One live fire at a time: a newer clean recompile supersedes an older
  // fire still waiting (or two would double-launch), which also honours disarming.
  S.armedFireGen = 0;
  // "dispatched", a skip sentence, or null for a silent return.
  S.fireOutcome = null;

  // The subject bus: phase "prepare" fires before the source render, so this
  // module knows the document before renderActiveOrig opens its model. The event
  // carries coordinates; the payload comes from AppLive.artifact().
  if (typeof document !== "undefined")
    document.addEventListener("kscope:subject", (e) => {
      const d = e && e.detail;
      if (!d) return;
      if (d.phase === "prepare") {
        const a = window.AppLive && AppLive.artifact && AppLive.artifact();
        if (a) setKernel(a.data, a.file, a.entry, a.look || null, true);
      } else if (d.phase === "ready" && !d.look && d.file === S.DOC.file && S.DOC.outcome) {
        const doc = S.DOC, selection = doc.selection, operation = doc.operation, outcome = doc.outcome;
        // Every ready listener installs its subject key before the saved result paints.
        queueMicrotask(() => restoreOutcome(doc, selection, operation, outcome));
      }
    });

  // SASS-input announcements carry coordinates only; the live state is re-read at
  // fire time through the dispatch's own pairing.
  if (typeof document !== "undefined") {
    document.addEventListener("kscope:compile-state", paintBroken);
    document.addEventListener("kscope:nokernel", () => {
      if (!S.busy && (S.DOC.statusKind === "idle" || S.DOC.statusKind === "nokernel")) {
        setStatus(idleHtml()); S.DOC.statusKind = "idle";
      }
      if (editable()) paintButtons();
    });
    document.addEventListener("kscope:gpu-changed", (e) => {
      const d = (e && e.detail) || {};
      sassInputChanged({ runOnSame: true,
                         label: "GPU " + (d.gpu_type || "auto") });
    });
    document.addEventListener("kscope:sass-input", (e) => {
      const d = (e && e.detail) || {};
      sassInputChanged({ always: !!d.always, label: d.what || "build input" });
    });
  }

  Object.assign(T, { $, AUTORUN_MODES, DIRTY_HTML, ERR_RE, IDLE_HTML, _statusChildren,
    AUTO_QUIET_MS, AUTO_RECHECK_MS, archTarget, armedNow, sharedNow, autoBag, autoDelayMs, autoTraces, buildArchNow, cancelAuto, cancelSassInput, computeDirty,
    dirtyExtras, editable, editorTexts, runnable, esc, lastRec, lsGet, lsSet, noteFork, paintButtons,
    paintMode, recompiled, resolveTargetArch, sameSubject, sanitizeName, saveExtraFiles,
    shotLive, splitModeBody, textNow, verifyScope });
  Object.assign(T, LiveParts.merge(S, T));
  Object.assign(T, LiveParts.status(S, T));
  Object.assign(T, LiveParts.inline(S, T));
  Object.assign(T, LiveParts.build(S, T));
  Object.assign(T, LiveParts.armed(S, T));
  const { applyOutcome, buildOwned, cancelSent, cfPost, conflictRecovery, documentCurrent,
    dropWorkingEdits, fireSassInput, foldHtml, forceInlineSass, statusLanded, putBack, rcHistory,
    rekeyDocBase, renderUnreachable, resetStatusToCurrent, runTrace, traceBody, setCompileErr, setStatus,
    setStatusBody, setStatusHead, stopTick, verifyNow, workingTexts } = T;
  window.LiveEdit = {
    // The Compiler card no longer holds a refused edit, so the strip stops saying that it does.
    cardSettled() { if (S.DOC.statusKind === "card-refused") resetStatusToCurrent(); },
    AUTO_MIN_S,
    autoDelayMs,       // tests + console: the idle delay the next automatic build waits
    register, setKernel, openFile, fileModel, pickGuestArch,
    workingTexts, dropWorkingEdits, putBack,
    forceInlineSass,
    verifyNow,
    // the strip's "Build the saved text" after a build refused saved_during_build (livestatus.js, pageacts.js)
    buildSaved: T.buildSaved,
    // a reset refused saved_during_build shows the same line (app_state.js checkoutState)
    showSaved: (p) => T.renderSavedDuringBuild(p),
    pendingVerify: () => (S.DOC.verify
      ? { name: S.DOC.verify.name, project: S.DOC.verify.project,
          target: S.DOC.verify.target } : null),
    setProjectFiles,
    subject: () => ({ file: S.DOC.file, name: S.DOC.name }),
    isDirty: () => S.DOC.dirty,
    // Whether `file`'s document, shown or kept, holds no unbuilt change (each open model reads its document's base),
    // or null when the page holds no document for it. sweepedit.js asks it before syncing a kept document.
    cleanFor: (file) => {
      const d = documentFor(file);
      return d ? documentClean(d) : null;
    },
    // A build of `file` the page did not load (a sweep save that landed while the person moved or typed): its
    // document, shown or kept, takes the build's main source `text` as its base, and the main model the same text,
    // only while the document holds no unbuilt change and its main model still reads `was`. Both are asked in the
    // same turn as the write, so newer typing is never written over. -> whether it did.
    rebaseClean: (file, was, text) => {
      const d = documentFor(file);
      if (!d || !documentClean(d)) return false;
      const main = d.paths[0], key = d.key(main);
      if (SrcView.textOf(key) !== was || !SrcView.syncClean(key, text, { text: was }).ok) return false;
      d.base[main] = text;
      if (d === S.DOC) computeDirty();
      return true;
    },
    // why the last armed runs did not go ahead of their patch's rows, oldest first: [ms, gate] (livearmed.js runAhead)
    aheadRefusals: () => (S.aheadRefusals || []).slice(),
    isFileDirty,
    onDirty: (cb) => dirtyCbs.push(cb),
    editable,
    readOnlyWhy,
    runnable,
    // Settles with the page's /api/status answer (null when the read failed), before which it builds and runs nothing
    // (editable). An agent's request waits for it (pairloop.js), and bounds the wait: the read has no deadline.
    statusSettled: () => S.statusRead || null,
    statusPending: () => S.API === undefined,
    isBusy: () => S.busy,
    resultsPending: () => [...resultWork].some(owner => owner.document === S.DOC && owner.selection === S.DOC.selection),
    isAutoBuildPending: () => autoTimer !== null,
    isBuildingCurrent: () => !!(S.DOC.operation?.kind === "build" && S.DOC.operation.pending && T.documentCurrent(S.DOC.operation) &&
      (!S.DOC.operation.snapshot || !T.outcomeStaleWhy(S.DOC.operation.snapshot))),
    isVerifyingCurrent: () => !!(S.DOC.operation?.pending && S.DOC.operation.proving && T.documentCurrent(S.DOC.operation)),
    // Only for the document it was recorded on, not its `_live` twin.
    // A clean editor will not build first, so changing project-only paths cannot lift its error.
    compileError: () => (S.DOC.compileError && S.DOC.compileError.file === S.DOC.file
      ? {...S.DOC.compileError, sourceChanged: !!T.outcomeStaleWhy(S.DOC.compileErrorSource, !S.DOC.dirty)} : null),
    inlineSassError: () => (S.DOC.compileError?.kind === "inline-sass" && !S.DOC.look
      ? S.DOC.inlineError || null : null),
    reportInlineError: (r) => {
      const failure = T.inlineFailure(r);
      T.renderOpError("inline SASS", 200, failure);
      return failure;
    },
    clearInlineError: () => {
      if (S.DOC.compileError?.kind === "inline-sass") window.LiveEdit.clearCompileError();
    },
    // a rebuild or a restore from the notice put a build that compiled on screen (staleness.js run)
    clearCompileError: () => {
      SrcView.setMarkers(null);
      setCompileErr(null);
    },
    showDiagnostic: (file, line) => {
      const path = T.diagnosticPath(file);
      if (path == null || !(line > 0)) return;
      window.AppLive?.showFile(path);
      window.SrcView?.revealLine(line);
      const ed = window.SrcView?._editor();
      ed?.setPosition({lineNumber: line, column: 1});
      ed?.focus();
    },
    forkNotice, noteFork,
    inlineSassBusy: () => S.inlineSassInFlight > 0,
    // the newest inline SASS patch out for the kernel ``name``, begun within ``withinMs`` (liveinline.js patchOutFor):
    // its id, or 0
    inlineSassPatchOut: (name, withinMs) => (T.patchOutFor ? T.patchOutFor(name, withinMs) : 0),
    // a build's loop is open: its armed steps have not all landed (livearmed.js loopOpen, loopEnd)
    loopOpen: () => (S.loopsOpen || 0) > 0,
    generation: () => S.DOC.selection,
    workingDocumentIdentity: () => S.workingDocument.identity,
    recompile: buildOwned,
    // the compile-only preview's Build, which the Execution pane's build button presses too (launchrun.js launch)
    guestBuild, guestEdit,
    runTrace,
    traceBody,
    // The fork name (`saxpy` reads back as `saxpy_live`); reloadTarget tells a rename from a subject switch. Before a
    // kernel opens it is the blank document's placeholder "live", which is no kernel (mainDocKey is null then).
    artifactName: () => S.DOC.name,
    reloadTarget: () => S.DOC.operation?.target || null,
    // The main document's model key (look mode: the frozen one's): write the main source there, never the focused tab.
    mainDocKey: () => (S.DOC.file ? S.DOC.key(S.DOC.paths[0] || "") : null),
    // The one accepted spelling of a name: a build's record is keyed by it, or the
    // flags land one directory away from the build (studio/kernelscope/docs/LAUNCH_SETTINGS.md).
    sanitizeName,
    archTarget,
    // A build body under the person's Split mode (its verify): splitModeBody, and splitModeBodyFor(op, body) for an op
    // whose serve may not take the key yet.
    splitModeBody, splitModeBodyFor,
    // Every file as the editor holds it, in /api/kernel_new's shape, or null.
    sourceBag: () => {
      if (!S.DOC.file || !SrcView.isReady()) return null;
      const texts = editorTexts();
      if (!String(texts[S.DOC.paths[0]] || "").trim()) return null;
      if (!S.DOC.multi) return { source: texts[""] };
      const files = {};
      S.DOC.paths.forEach(p => { files[p] = texts[p]; });
      return { files, main: S.DOC.paths[0] };
    },
    // Read-only: the step armed after a build. `auto` as armedNow's: false asks for a Build press's (the launch tab,
    // the import dialog); left out, it is the build in flight's own (outputpane.js runPending).
    armedMode: (auto) => armedNow(auto),
    // the step the build loop runs after a build while auto is on, and whether this GPU offers a step (SHARED_STEPS)
    stepNow, stepOffered,
    // Multi-perf's steps in order: run() runs the chain (no Overview button since 2026-11-27); steps() its steps (NCU
    // only where offered), steps(text) a trigger's own list; note() says why NCU dropped out. `req`: the agent's request id
    // (pairloop.js step), which the chain's loop record and results carry, so the pair credits it only what it sent.
    queue: { run: (steps, stepLaunch, req) => T.queueNow(steps, stepLaunch, undefined, req), steps: (text) => (text == null ? T.queueSetting()
      : LiveParts.queueSteps(text, AUTORUN_MODES)), note: () => T.queueNote(),
      state: () => (S.queue ? Object.assign({}, S.queue) : null),
      // the cancel id the running chain's steps carry, else null (outputpane.js awayCancel)
      press: () => (S.queue && S.queue.state === "running" && S.chainPress) || null,
      // Everything (`mode` "all"): every capture this serve offers, through the same runner.
      all: { run: () => T.queueNow(null, null, "all"), steps: () => T.queueSetting("all"), note: () => T.queueNote("all") } },
    // A GPU pick that presses its verb itself (launchrun.js runOn) answers the switch's trigger.
    cancelSassInput,
    // The file-watch seam (docs/FILE_WATCH.md): a watched file lands as an edit, a
    // build-at-once uses autoBag, and dispatchSeq says whether a build took the text.
    ensureModel,
    modelKey,
    autoBag,
    guestShare: (label) => guestBuild({ share: true, label }),
    // every file the build reads, as it stands now: what a guest's Share confirm compares (share.js)
    buildTexts: () => editorTexts(),
    dispatchSeq: () => S.dispatchSeq,
  };

})();
