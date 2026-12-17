// Launch-plan editor and actions, mounted in the output pane's `launch` tab.
// A TOML plan is data; a Python plan computes inputs in a subprocess.
// Every action sends `plan: true`, so geometry, inputs, expectations and
// tolerances resolve the same way. Contract: docs/LAUNCH_PLAN.md.
(function () {
  "use strict";

  const S = {}, T = {};
  const { ktimeBlockCount, NO_BLOCKS_WHY, BLOCKS_READING_WHY, ktimeBlocksWhy, userTypes, KT,
    esc, POINT_CLASSES, BLOCKS_PICK, VERBS, VERB_ORDER, KIND_VERBS, AUTORUN_MODES, BENCH_BODY,
    PROF_MODES, FORMATS, FORMAT_LABEL, FORMAT_LANG, formatLabel, langFor, formatOf, kindOf,
    verbsFor, hasVerb, subjectKey, sameSubject, subjectLabel, planBody, parseWarp,
    parseLaneList, parseRowRanges, parseCtaText, paramsFor, compareChoice, compareWhyNot, phasedTimingOf, phasedOn, blockedFor, gpuBlockedFor, itersBoxShown,
    ktimeOptions, ktimeWarpEdit, ktimeWarpPreset, ktimeWarpText, ktimeWarpControl,
    ktimePlanLine, ktimeWarpsChip, ktimeOmissionAt, ktimeLoopCounts, ktimePlanMarks, ktimeOutsideLine,
    ktimeKeepFallback, ktimeCostChoice, ktimeSettleOf, ktimeSettleEdit, ktimeSectionsOf, ktimeSectionsText,
    ktimeSectionsEdit, ktimeSectionsChange, ktimeMarksParam, ktimeMarksDecision,
    ktimeMarksMismatch, ktimeSummaryText, ktimeSummaryParts, LATENCY_MODES, LATENCY_NAMES,
    LATENCY_DEFAULT, LOOP_MENU, LOOP_NAMES, LOOP_OUTSIDE, isRingLoop, RING_STORAGES, RING_SCOPES, CLASS_PRESET_LABEL,
    ktimeClasses, ktimeOpcodes, ktimeClassPreset, ktimeClassEdit, ktimeClassText,
    ktimeClocksText, markBase, summaryLine, onRunLine, planRefusal, chainBlockedFor, atRiskLine, serveFailed, serveFailNote, carriesEval, writtenPlan, evaluatedPlan, planBroken, brokenLine, headerOf,
    headerChip, headerTitle, headerWarn, waitFor, newCancelId, NOGPU_REFUSAL,
    NOGPU_SHORT, CPU_ONLY_REFUSAL, loopModeOf, loopModeRemoved, lsGetRaw, lsSetRaw, LS_LOOPS, LOOP_MODES,
    registerModeOf, ktimeSelection, NO_MARKS_WHY, SCHEDULE_DEFAULT, STORE_CACHES,
    COMPARE_TARGETS, compareTarget, setCompareTarget, isTutorialDefault, expectedOn, setExpectedOn } = typeof LaunchRules === "object" ? LaunchRules : require("./launchrules.js");

  // What the trace verb captures on a kernel with __sass__ blocks; per session.
  S.TRACE_SCOPE = "block";
  S.TRACE_REF = true;

  const blocksLabel = (nb) => nb == null ? /* not a wait: an abbreviated value or static text. */ "SASS blocks (…)"
    : nb ? `SASS blocks (${nb})` : "SASS blocks (none here)";
  let subjectFn = () => null;
  // The serve's answers for the loaded artifact, keyed by the patch each one
  // names: {name, data, by, older, asked, failed, retryAt, wait}.
  let KTANS = null;
  function loadedArtifact() {
    return window.AppLive && AppLive.artifact && AppLive.artifact();
  }
  function loadedName() {
    const a = loadedArtifact();
    return a && a.file ? String(a.file).replace(/\.json$/, "") : null;
  }
  function artifactBlocks() {
    const a = loadedArtifact();
    return ktimeBlockCount(a && a.data && a.data.inline_sass, undefined, null);
  }
  function ktimeAnswers() {
    const a = loadedArtifact(), name = loadedName(), data = a ? a.data : null;
    if (!KTANS || KTANS.name !== name || KTANS.data !== data)
      KTANS = { name, data, by: {}, older: false, asked: {}, failed: {}, retryAt: {}, wait: null };
    return KTANS;
  }
  // {name, top, served, known, wait, pending}. An answer counts only when the
  // patch it names is the SASS pane's stack top: a reply naming p3 never counts
  // for p2. `known` false = no answer for the top yet.
  function blocksFor() {
    const name = loadedName();
    const SE = window.SassEdit;
    const cs = SE && SE.cubinState ? SE.cubinState() : null;
    const kb = SE && SE.ktimeBlocks ? SE.ktimeBlocks() : null;
    // No SASS pane, or a static viewer artifact (no serve to ask): the artifact's own blocks.
    if (!cs || (!kb && cs.live === false))
      return { name, top: 0, served: undefined, known: true };
    const A = ktimeAnswers();
    if (!kb || kb.name !== name) {
      if (cs.fetching) return { name, top: null, served: undefined, known: false, wait: true, pending: true };
      if (A.older) return { name, top: null, served: undefined, known: true };
      return A.wait ? { name, top: null, served: A.wait, known: true }
        : { name, top: null, served: undefined, known: false, wait: true };
    }
    const top = Number.isInteger(kb.top) ? kb.top : 0;
    if (kb.older || A.older) return { name, top, served: undefined, known: true };
    const sb = kb.sass_blocks;
    if (sb && typeof sb === "object" && Number(sb.patch_id) === top)
      return { name, top, served: sb, known: true };
    if (A.by[top]) return { name, top, served: A.by[top], known: true };
    return { name, top, served: undefined, known: false };
  }
  // Null while the serve's answer for the capture's patch is being read.
  function sassBlockCount() {
    try {
      if (!artifactBlocks()) return 0;
      const b = blocksFor();
      if (!b.known) return null;
      return ktimeBlockCount(loadedArtifact().data.inline_sass, b.served, subjectFn());
    } catch (e) { return 0; }
  }
  function sassBlocksWhy() {
    try {
      if (!artifactBlocks()) return NO_BLOCKS_WHY;
      const b = blocksFor();
      if (!b.known) return BLOCKS_READING_WHY;
      return ktimeBlocksWhy(loadedArtifact().data.inline_sass, b.served, subjectFn(), b.top);
    } catch (e) { return NO_BLOCKS_WHY; }
  }
  // {supported, count} or null while unknown.
  let marksInfoFn = () => null;
  function ktimeClassControl(users, opsText, saveName) {
    // A disabled option shows no tooltip, so each option says why it is off.
    const nb = sassBlockCount(), bwhy = nb ? "" : sassBlocksWhy();
    const mi = marksInfoFn();
    const nm = mi && mi.supported ? mi.placed : 0;
    users = users || userTypes();
    const builtIn = KT.BUILTINS.map(t => t.id === "blocks"
      ? `<option value="blocks"${nb ? "" : " disabled"}>${blocksLabel(nb)}</option>`
      : t.id === "marks"
        ? `<option value="marks"${nm ? "" : " disabled"}>${esc(t.label)}${nm ? "" : mi && mi.loading ? /* not a wait: an abbreviated value or static text. */ " (…)" : " (no marks here)"}</option>`
        : `<option value="${esc(t.id)}">${esc(t.label)}</option>`).join("");
    const mine = users.map(t => `<option value="${esc(KT.userId(t.name))}">${esc(t.name)}</option>`).join("");
    return `<span class="lx-kt-classes">` +
      `<select id="lxKtType" data-kt-class="preset" aria-label="what to time">` +
        `<optgroup label="Built in">${builtIn}</optgroup>` +
         `<optgroup label="My types">${mine}<option value="custom">Custom${/* not a wait: an action label, input hint or layout measurement. */ "…"}</option></optgroup></select>` +
      // The pick button is always there and names what the choice times; any change in its list makes it Custom.
      `<button type="button" data-kt-class="pick" aria-label="pick point classes" aria-expanded="false">pick</button>` +
      `<span class="lx-kt-cpop" role="group" aria-label="point classes" hidden>` +
        POINT_CLASSES.map(k => `<label title="${esc(KT.CLASS_TIPS[k])}" data-tip="help"><input type="checkbox" data-kt-class="classes" value="${k}" aria-label="class ${k}"> ${k}</label>`).join("") +
        `<label title="${esc(bwhy || "Time each __sass__ block of your kernel from its first row to its last.")}" data-tip="${bwhy ? "info" : "help"}"><input type="checkbox" data-kt-class="classes" value="${BLOCKS_PICK}" aria-label="SASS blocks"${nb ? "" : " disabled"}> SASS blocks</label>` +
        `<label class="lx-kt-cops">opcodes <input type="text" data-kt-class="opcodes" spellcheck="false" placeholder="LDG.E.128*, HMMA*" aria-label="opcode patterns" value="${esc(opsText || "")}" ` +
          `title="Also time the waits whose producing instruction matches one of these patterns. Write each as the SASS pane prints it; * matches anything." data-tip="help"></label>` +
        `<span class="lx-kt-csave"><input type="text" data-kt-class="savename" spellcheck="false" maxlength="${KT.NAME_MAX}" placeholder="type name" aria-label="new type name" value="${esc(saveName || "")}">` +
          `<button type="button" data-kt-class="save" title="Save this choice under a name; it then appears in the Waits menu under My types" data-tip="help">Save as type</button>` +
          `<button type="button" class="lx-kt-typesbtn" id="lxKtTypes" title="Rename or delete your saved types (Settings › Warp timeline)" data-tip="help">types${/* not a wait: an action label, input hint or layout measurement. */ "…"}</button>` +
          `<em class="lx-kt-csaved" role="status"></em></span>` +
      `</span></span>`;
  }

  // A python plan may import one header module (docs/LAUNCH_PLAN.md); every plan read reports it.

  const API = { VERBS, VERB_ORDER, KIND_VERBS, AUTORUN_MODES, BENCH_BODY, PROF_MODES,
                FORMATS, FORMAT_LABEL, FORMAT_LANG, formatLabel, langFor, formatOf,
                kindOf, verbsFor, hasVerb, subjectKey, sameSubject,
                subjectLabel, planBody, parseWarp, parseLaneList, parseRowRanges, parseCtaText, paramsFor, blockedFor, gpuBlockedFor,
                itersBoxShown, phasedTimingOf, phasedOn, compareChoice, compareWhyNot,
                COMPARE_TARGETS, compareTarget, setCompareTarget, isTutorialDefault, expectedOn, setExpectedOn,
                ktimeOptions, ktimeWarpEdit, ktimeWarpPreset, ktimeWarpText,
                ktimeWarpControl, ktimePlanLine, ktimeWarpsChip, ktimeOmissionAt, ktimeLoopCounts, ktimePlanMarks, ktimeOutsideLine, ktimeKeepFallback,
                ktimeCostChoice, ktimeSettleOf, ktimeSettleEdit, ktimeSectionsOf, ktimeSectionsText, ktimeSectionsEdit, ktimeSectionsChange, ktimeMarksParam, ktimeMarksDecision, ktimeMarksMismatch, ktimeSummaryText, ktimeSummaryParts,
                LATENCY_MODES, LATENCY_NAMES, LATENCY_DEFAULT, LOOP_MENU, LOOP_NAMES, LOOP_OUTSIDE, isRingLoop, RING_STORAGES, RING_SCOPES,
                POINT_CLASSES, CLASS_PRESET_LABEL, ktimeClasses, ktimeOpcodes, ktimeClassPreset,
                ktimeClassEdit, ktimeClassText, ktimeClassControl, ktimeBlockCount, ktimeBlocksWhy, ktimeClocksText, markBase,
                summaryLine, onRunLine, planRefusal, chainBlockedFor, atRiskLine, serveFailed, serveFailNote, carriesEval, writtenPlan, evaluatedPlan, planBroken, brokenLine,
                headerOf, headerChip, headerTitle,
                headerWarn, waitFor, newCancelId, NOGPU_REFUSAL, NOGPU_SHORT };

  if (typeof document === "undefined") {
    if (typeof module === "object" && module.exports) module.exports = API;
    return;
  }

  const $ = (id) => document.getElementById(id);

  S.HOST = null;
  S.SUB = null;
  subjectFn = () => (S.SUB && S.SUB.fn) || null;
  // The pane follows the viewer's subject; arm() aims one dispatch.
  S.SGEN = 0;           // subject generation (drops stale replies)
  S.PLAN = null;        // last /api/plan read payload for SUB
  S.PLAN_ERR = null;    // read error, in words
  S.LOADING = null;     // in-flight plan read (Promise)
  S.PLAN_ARTIFACT = null;   // the artifact whose plan read last landed and painted (artifactNow)
  S.TEXT = "";          // the editor text (what the pane last saw)
  S.DIRTY = false;      // editor text differs from the saved file
  S.SAVING = null;      // in-flight save (Promise)
  let SAVING_GEN = -1;  // the subject generation SAVING belongs to
  let SAVE_READ = null; // {key, done}: the save's network reply, before its UI callbacks
  S.SAVE_TIMER = null;
  S.SAVE_ERR = "";      // last save/eval error line
  // Why the last save failed: the gates stop waiting on a save that will never finish.
  S.SAVE_FAIL = "";
  // Unsent plan text of kernels the pane left, kept until that text is saved: {text, why}.
  const DRAFTS = new Map();
  S.STATUS = "";                // status-line text (html)
  Object.assign(S, { NOTE: "", NOTE_WHY: "" });
  S.RESULT = "";          // last engine line
  S.RESULT_CLOCK = null;  // the dispatch clock that result belongs to
  Object.assign(S, { BUSY: false, BUSY_WORD: "", BGEN: 0 });
  S.HOLD_INFO = null;  // {verb, name, press} of a GPU op run under holdBusy
  S.INFLIGHT = null;   // {sub, verb, cancel_id} of the GPU op this pane dispatched
  S.QUEUED = null;     // {verb, power, opts}: the one press queued behind INFLIGHT, in this page only (launchrun.js press)
  S.PENDING = null;    // in-flight prepare (for ready())
  S.TIMED = false;     // per-launch Time override
  // KSettings owns the "launch.*" values; the checkboxes and the settings dialog write through it.
  S.PLANCOMMENTS = KSettings.get("launch.planComments");
  // What a Run or Perf compares against, kept per kernel in this browser (LaunchRules.compareTarget).
  Object.defineProperty(S, "CMP", {
    get: () => (S.SUB ? LaunchRules.compareTarget(S.SUB.name) : "none"),
    set: (v) => { if (S.SUB) LaunchRules.setCompareTarget(S.SUB.name, v); },
    configurable: true });
  Object.defineProperty(S, "EXPECTED", {
    get: () => (!S.SUB || LaunchRules.expectedOn(S.SUB.name)),
    set: (v) => { if (S.SUB) LaunchRules.setExpectedOn(S.SUB.name, !!v); },
    configurable: true });
  // Both start on the source's reference. Only a tutorial gets the tutorial label.
  LaunchRules.setCompareDefault(
    (kernel) => typeof tutorialOf === "function" && !!tutorialOf({ file: kernel + ".json" }),
    (kernel) => typeof subjScratchRow === "function" && subjScratchRow(kernel + ".json")?.compare_default === true);
  S.RB_INPUTS = KSettings.get("launch.readback.inputs");
  S.RB_OUTPUTS = KSettings.get("launch.readback.outputs");
  S.READBACK_STORAGE = KSettings.get("launch.readback.storage");
  S.PROFMODE = KSettings.get("launch.profileMode");  // wire default remains PROF_MODES[0]
  S.KTLOOPS = loopModeOf(lsGetRaw(LS_LOOPS));        // ktime loop mode (D8)
  // A keep saved before the serve dropped it (first + last, and with sum & worst) runs as `last`. The
  // keep row says why while this kernel's keep is that fallback (S.KTLOOPSGONE), and the stored
  // choice is rewritten, so the note shows once per browser.
  const LOOPS_GONE_LS = loopModeRemoved(lsGetRaw(LS_LOOPS));
  if (LOOPS_GONE_LS) lsSetRaw(LS_LOOPS, S.KTLOOPS);
  S.KTLOOPSGONE = LOOPS_GONE_LS;
  // The capture fold starts open: a first visit shows the form until the tab knows whether the kernel has a capture.
  Object.assign(S, { KTCAPTURE: {}, KTOPEN: true, KTMORE: false, KTPREVIEW: null, KTERROR: "" });
  S.KTWARN = "";          // what the last press went without (its marks, unread)
  S.KTPREVIEWPID = null;  // the patch the preview plan was made on
  // The serve's "not runnable" for a patch's capture plan, for that kernel, build and patch only.
  S.KTTWIN = null;
  // The ⚑ toggle: undefined = on, "off", or {skip: [names]}.
  Object.assign(S, { KTTYPE: null, KTMARKS: undefined });
  // Keep was chosen for this kernel (else it follows `kt.loops`, the last keep anywhere).
  S.KTLOOPSSET = false;
  // Per-kernel capture settings survive a reload in this browser only (pane
  // state, docs/SETTINGS.md). Bounded to KT_KEEP_KERNELS kernels.
  const LS_CAPTURE = "kt.capture@2:";
  // Settings the page no longer offers: a saved choice is dropped, so the serve's default rides
  // (exit yield free-warp, global timer on, exit store width auto).
  const KT_REMOVED = ["exit_yield", "timebase", "store_width"];
  const KT_KEEP_KERNELS = 64;
  const captureKey = (s) => LS_CAPTURE + subjectKey(s);
  function loadCapture(s) {
    if (!s) return null;
    let o = null;
    try { o = JSON.parse(lsGetRaw(captureKey(s)) || "null"); } catch (e) { o = null; }
    if (!o || typeof o !== "object" || o.v !== 2 || !o.capture || typeof o.capture !== "object" ||
        Array.isArray(o.capture)) return null;
    const capture = {};
    for (const [k, v] of Object.entries(o.capture))
      if (/^[a-z_]+$/.test(k) && !KT_REMOVED.includes(k) && ["string", "boolean", "number"].includes(typeof v))
        capture[k] = v;
    // each Stamps choice's measured cost on this kernel (launchrun.js): a ratio per choice
    const costs = o.capture.costs && typeof o.capture.costs === "object" && !Array.isArray(o.capture.costs)
      ? Object.fromEntries(Object.entries(o.capture.costs).filter(([c, r]) => /^[a-z]+$/.test(c) && Number.isFinite(r) && r > 0))
      : {};
    if (Object.keys(costs).length) capture.costs = costs;
    // Evict last left the page the same day: a saved one falls back to normal.
    if ("store_cache" in capture && !STORE_CACHES.includes(capture.store_cache)) delete capture.store_cache;
    const marks = o.marks === "off" ? "off"
      : o.marks && Array.isArray(o.marks.skip) ? { skip: o.marks.skip.map(String).slice(0, 256) } : undefined;
    const gone = loopModeRemoved(o.loops);
    return { capture, loops: LOOP_MODES.includes(o.loops) ? o.loops : gone ? loopModeOf(o.loops) : null, gone,
             type: typeof o.type === "string" ? o.type : null, marks };
  }
  let KTSAVETIMER = null;
  // A kernel back at every default forgets its record.
  function saveCapture(now) {
    if (KTSAVETIMER) { clearTimeout(KTSAVETIMER); KTSAVETIMER = null; }
    const s = S.SUB;
    const write = () => {
      KTSAVETIMER = null;
      if (!s || s !== S.SUB) return;
      try {
        if (!captureChanged() && !S.KTCAPTURE.costs) { localStorage.removeItem(captureKey(s)); return; }
        localStorage.setItem(captureKey(s), JSON.stringify({ v: 2, t: Date.now(), capture: S.KTCAPTURE,
          loops: S.KTLOOPSSET ? S.KTLOOPS : null, type: S.KTTYPE, marks: S.KTMARKS }));
        const mine = [];
        for (let i = 0; i < localStorage.length; i++) {
          const k = localStorage.key(i);
          if (k && k.startsWith(LS_CAPTURE)) {
            let t = 0;
            try { t = +(JSON.parse(localStorage.getItem(k)) || {}).t || 0; } catch (e) { t = 0; }
            mine.push([t, k]);
          }
        }
        if (mine.length > KT_KEEP_KERNELS)
          mine.sort((a, b) => a[0] - b[0]).slice(0, mine.length - KT_KEEP_KERNELS)
            .forEach(([, k]) => localStorage.removeItem(k));
      } catch (e) { /* no storage: the choices last this page load */ }
    };
    if (now) write(); else KTSAVETIMER = setTimeout(write, 250);
  }
  // No latency here: each capture mode has its own default, which no stored latency means, so a stored one is
  // always a choice and is kept for the mode it was made in. No capture mode either: with none chosen the serve
  // picks what to stamp and how for the kernel (ktimePicked), so Detailed is a choice too, and is remembered.
  const KT_DEFAULTS = { quick: false, homes: "auto", wait_shape: "auto",
    store_cache: "normal", schedule: SCHEDULE_DEFAULT, persistent: false };
  // A measured cost (costs) is no choice: it keeps the record, but changes no setting.
  const captureDefault = (k, v, K) => v == null || v === "" || k === "costs" ||
    (k === "register_mode" ? v === registerModeOf("", K.capture_mode)
      : Object.prototype.hasOwnProperty.call(KT_DEFAULTS, k) && String(v) === String(KT_DEFAULTS[k]));
  const captureChanged = () => Object.entries(S.KTCAPTURE).some(([k, v]) => !captureDefault(k, v, S.KTCAPTURE)) ||
    S.KTMARKS !== undefined || !!S.KTTYPE || S.KTLOOPSSET;

  // The marks of the capture's function (GET /api/ktime_marks), from one switchable
  // source (setMarksSource: tests). A serve without the endpoint answers
  // `supported: false`: no toggle, and requests keep their bytes.
  let MARKS_SOURCE = null, MARKS_READ = null;
  S.MARKS = null;
  // One 404 per page load, not one per kernel.
  let SERVE_NO_MARKS = false;
  // Each function's last answer: another listing of it shows that list until its
  // own answer lands, and a press meanwhile carries the marks it knows.
  const MARKS_LAST = new Map();
  S.KTMARKSWAIT = null;
  const MARKS_WAIT_MS = 10000;
  async function serveMarks(q) {
    if (SERVE_NO_MARKS) return { unsupported: true };
    // While the capture form shows, a capture is likely next, so the serve starts its ktime worker now;
    // a refresh a SASS-pane edit sends to a hidden panel asks for nothing (a worker lives up to 2 h).
    const panel = typeof document !== "undefined" && document.getElementById ? document.getElementById("opPanel-ktime") : null;
    const shown = !!(S.KTFORM && S.KTFORM.isConnected && panel && panel.style.display !== "none"
                     && document.visibilityState !== "hidden");
    const t = await Panes.httpJson("api/ktime_marks?" + new URLSearchParams(shown ? { ...q, prewarm: "1" } : q).toString(), { cache: "no-store" });
    if (!t.sent) return null;
    const j = t.parsed ? t.json : null;
    // A 404 in the serve's own words (no such artifact) is an answer.
    if (j && j.code === "unknown_endpoint") { SERVE_NO_MARKS = true; return { unsupported: true }; }
    if (!j) return null;
    if (j.ok === false) return { error: j.error || "the serve refused the marks read" };
    return j;
  }
  function marksQuery() {
    const name = S.SUB && kindOf(S.SUB) === "artifact" ? S.SUB.name : null;
    const fn = S.SUB && S.SUB.fn;
    if (!name || !fn) return null;
    const kb = window.SassEdit && SassEdit.ktimeBlocks ? SassEdit.ktimeBlocks() : null;
    const q = { name, function: fn };
    if (kb && kb.name === name && Number.isInteger(kb.top) && kb.top) q.patch_id = kb.top;
    return q;
  }
  function refreshMarks(force) {
    const q = marksQuery();
    if (!q) { S.MARKS = null; return Promise.resolve(null); }
    const key = JSON.stringify(q), fnKey = JSON.stringify([q.name, q.function]);
    if (!force && S.MARKS && S.MARKS.key === key && S.MARKS.state !== "error") return MARKS_READ || Promise.resolve(S.MARKS);
    if (!force && S.MARKS && S.MARKS.key === key && S.MARKS.state === "error" && Date.now() < S.MARKS.retryAt)
      return Promise.resolve(S.MARKS);
    const same = S.MARKS && S.MARKS.key === key ? S.MARKS : null;
    const had = same && same.supported != null ? same : MARKS_LAST.get(fnKey) || same;
    S.MARKS = { key, state: "loading", supported: had ? had.supported : null, list: had ? had.list : [],
              tries: same ? same.tries || 0 : 0 };
    paintMarks();
    const mine = S.MARKS;
    const src = MARKS_SOURCE || serveMarks;
    const read = MARKS_READ = Promise.resolve().then(() => src(q)).catch(() => null).then((r) => {
      if (S.MARKS !== mine) return S.MARKS;
      if (MARKS_READ === read) MARKS_READ = null;
      // A reply that does not name this query (schema, kernel, function, patch) is a failed read.
      const wrong = r && !r.unsupported && Array.isArray(r.marks) ? ktimeMarksMismatch(q, r) : "";
      if (r && r.unsupported) S.MARKS = { key, state: "ok", supported: false, list: [] };
      else if (r && Array.isArray(r.marks) && !wrong) S.MARKS = { key, state: "ok", supported: true,
        list: r.marks.filter(m => m && typeof m.name === "string" && m.name) };
      else {
        const tries = (mine.tries || 0) + 1;
        S.MARKS = { key, state: "error", supported: mine.supported, list: mine.list || [], tries,
                  error: wrong || (r && r.error) || "the marks could not be read",
                  retryAt: Date.now() + Math.min(30000, 1000 * 2 ** tries) };
      }
      if (S.MARKS.state === "ok") MARKS_LAST.set(fnKey, { supported: S.MARKS.supported, list: S.MARKS.list });
      paintMarks();
      return S.MARKS;
    });
    return read;
  }
  function marksRead() {
    const q = marksQuery();
    if (!q) return null;
    if (!S.MARKS || S.MARKS.key !== JSON.stringify(q)) return { known: false, pending: true, list: [] };
    return { known: S.MARKS.supported === true || S.MARKS.supported === false, supported: S.MARKS.supported === true,
             list: S.MARKS.list || [], pending: S.MARKS.state === "loading",
             error: S.MARKS.state === "error" ? S.MARKS.error || "the read failed" : "" };
  }
  // Orphan and ambiguous marks are listed, not timed.
  const markPlaced = (m) => ["placed", "moved", "check"].includes(m && m.status || "placed");
  function marksInfo() {
    if (!S.MARKS || S.MARKS.key !== JSON.stringify(marksQuery())) return null;
    return { supported: S.MARKS.supported === true, count: S.MARKS.list.length,
             placed: S.MARKS.list.filter(markPlaced).length,
             loading: S.MARKS.state === "loading", list: S.MARKS.list };
  }
  marksInfoFn = marksInfo;
  const typeIsMarks = () => ktimeClassPreset(ktimePoints(), null, S.KTTYPE) === "marks";
  function ktimePoints() {
    try { return ktimeSelection(S.KTCAPTURE.points, "points") || {}; } catch (e) { return {}; }
  }
  const marksDecision = (what) => ktimeMarksDecision(S.KTMARKS, marksRead(), typeIsMarks(),
    S.KTCAPTURE.capture_mode === "lifetime", what);
  function marksParamNow() {
    return marksDecision().param;
  }
  // Markers only with nothing to time would measure entry and exits only, never what was asked.
  function ktimeMarksWhy() {
    // A placed mark must ride: orphans alone time nothing.
    if (S.KTCAPTURE.capture_mode === "lifetime" || !typeIsMarks() || marksRiding() > 0) return "";
    const r = marksRead();
    if (!r || !r.known) return "";
    const mi = marksInfo();
    if (mi && mi.supported && mi.placed) return "Markers only: every mark is unchecked in the ⚑ list — check one";
    if (mi && mi.supported && mi.count) return "Markers only: no mark of this kernel is placed — see the ⚑ list";
    if (mi && mi.supported === false) return "Markers only: this serve has no marks — pick another type in time";
    return "Markers only: this kernel has no marks — " + NO_MARKS_WHY.replace(/^Place/, "place");
  }
  let paintMarks = () => {};
  // A reader's choice survives result arrivals; a validation failure may open it.
  Object.assign(S, { KTHAS: null, KTUSEROPEN: null });
  Object.assign(S, { KTCLASSCUSTOM: false, KTCLASSOPEN: false });
  // The serve's block count can land after the form painted.
  S.KTSYNCCLASSES = null;
  S.KTFORM = null;          // the rendered capture form (#ktCapture)
  let KTBLOCKSREAD = null;  // this pane's read in flight: {A, key}
  // Read sass_blocks when the SASS pane's state does not cover the capture's
  // patch. The answer is kept under the patch it names, which may not be the one
  // asked for. A read with no reply is retried (1 s backing off to 30 s) while
  // the form shows. With no SASS pane state yet, its own read is awaited first.
  async function refreshKtimeBlocks(settled) {
    if (!artifactBlocks()) return;
    const b = blocksFor();
    if (!b.name || b.known || b.pending) return;
    const idle = () => {
      const cs = window.SassEdit && SassEdit.cubinState ? SassEdit.cubinState() : null;
      return !cs || !cs.fetching;
    };
    // the SASS pane starts its read in the task that emptied its state
    if (b.wait && !settled) { queueMicrotask(() => { if (idle()) refreshKtimeBlocks(true); }); return; }
    const A = ktimeAnswers(), key = b.wait ? "wait" : "p" + b.top;
    if (A.asked[key] || Date.now() < (A.retryAt[key] || 0)) return;
    if (KTBLOCKSREAD && KTBLOCKSREAD.A === A && KTBLOCKSREAD.key === key) return;
    const read = KTBLOCKSREAD = { A, key };
    let p = null;
    try {
      if (window.Panes && typeof Panes.fetchPatches === "function")
        p = await Panes.fetchPatches(b.name);
    } catch (e) { p = null; }
    if (KTBLOCKSREAD === read) KTBLOCKSREAD = null;
    if (ktimeAnswers() !== A) return;          // another artifact, or a new load of it
    if (!p || typeof p !== "object") {
      if (Panes.preview()) return;             // a read a visitor's preview lacks is never asked again (preview.js)
      const n = A.failed[key] = (A.failed[key] || 0) + 1;
      const ms = Math.min(30000, 1000 * 2 ** (n - 1));
      A.retryAt[key] = Date.now() + ms;
      const retry = () => {
        if (ktimeAnswers() !== A || !S.KTFORM || !S.KTFORM.isConnected) return;
        if (!S.KTFORM.getClientRects().length) { setTimeout(retry, 5000); return; }
        refreshKtimeBlocks();
      };
      setTimeout(retry, ms + 20);
      return;
    }
    A.asked[key] = true;
    const sb = p.sass_blocks;
    if (!sb || typeof sb !== "object") A.older = true;
    else if (Number.isInteger(sb.patch_id)) {
      A.by[sb.patch_id] = sb;
      if (key === "wait") A.wait = sb;
    }
    if (S.KTSYNCCLASSES) S.KTSYNCCLASSES();
  }
  S.KTCONTEXT = null;            // identity/text behind the displayed plan
  function marksSignature() {
    const p = marksParamNow();
    if (p === undefined) return "";
    const r = marksRead();
    const list = r && r.known && r.supported ? r.list : [];
    return JSON.stringify([p, list.map(m => [m.name, m.kind, m.status || "", m.at || m.first || "", m.last || ""])]);
  }
  // A stale preview reads "Earlier plan — check again" and its numbers are not quoted.
  function previewStale() {
    if (!S.KTPREVIEW || !S.KTCONTEXT) return false;
    const artifact = window.AppLive && AppLive.artifact ? (AppLive.artifact() || {}).data : null;
    return S.KTCONTEXT.text !== S.TEXT || S.KTCONTEXT.artifact !== artifact ||
      S.KTCONTEXT.stack !== JSON.stringify(stackNow()) || S.KTCONTEXT.marks !== marksSignature();
  }
  const livePreview = () => S.KTPREVIEW && !previewStale() ? S.KTPREVIEW : null;
  // Its checkbox lives on the NCU profile tab (outputpane.js); this module reads the value.
  S.REPORT = !!KSettings.get("launch.profileReport");
  const syncBox = (id, v) => {
    const el = $(id);
    if (el) { if (el.type === "checkbox") el.checked = !!v; else el.value = String(v); }
  };
  KSettings.on("ktime.types", () => { if (S.HOST && hasVerb(S.SUB, "ktime")) paint(); });
  // the CUDA trace tab's line range shows only while its box records the CUDA ops
  KSettings.on("output.traceOps", () => { if (S.HOST) paint(); });
  // each CUDA trace setting changes what the next capture holds, so the size chip asks again (a scope change
  // repaints the pane, which asks too)
  ["output.traceWarp", "output.traceIters", "output.traceLines", "output.traceOps"].forEach((key) =>
    KSettings.on(key, () => { if (window.OutputPane && OutputPane.paintTraceSize) OutputPane.paintTraceSize(); }));
  ["first", "count", "cta", "warpInCta", "captureMode", "fence", "ringBytes", "keep", "reads", "blocks", "range",
   "profile"].forEach((k) => KSettings.on("sasstrace." + k, () => {
    if (window.OutputPane && OutputPane.paintSassTraceSize) OutputPane.paintSassTraceSize(); }));
  // Their selects are the Overview's save line (outputpane.js paintH5Save); the request reads these.
  KSettings.on("launch.readback.inputs", (v) => { S.RB_INPUTS = v; });
  KSettings.on("launch.readback.outputs", (v) => { S.RB_OUTPUTS = v; });
  KSettings.on("launch.readback.storage", (v) => { S.READBACK_STORAGE = v; });
  KSettings.on("launch.profileMode", (v) => { S.PROFMODE = String(v); syncBox("lxProfMode", v); });
  KSettings.on("launch.profileReport", (v) => { S.REPORT = !!v; syncBox("lxProfReport", v); });
  KSettings.on("launch.planComments", (v) => { S.PLANCOMMENTS = !!v; const fs = $("lxFormat"); if (fs) fs.value = selFormatValue(); });
  // The page's serve status (panes_base.js statusNow): undefined until it answers, null when it has not, else the status.
  Object.defineProperty(S, "STATE", { get: () => (window.Panes && Panes.statusSync ? Panes.statusSync() : null) });
  S.LASTVERB = "run";   // Ctrl/⌘-Enter in the plan editor
  // The last GPU action a person started, for "rerun last". Recorded once the
  // press is accepted, never for a refused one or an armed fire. Page-scoped.
  let LASTGPU = null;          // {verb, params, subject: {name, fn}}
  function recordPress(word, sub, params) {
    if (!sub || kindOf(sub) !== "artifact" || AUTORUN_MODES.indexOf(word) < 0) return;
    const p = params ? Object.assign({}, params) : null;
    if (p) { delete p.cancel_id; delete p.plan_only; }
    LASTGPU = { verb: word, params: p, subject: { name: sub.name || null, fn: sub.fn || null } };
    try { document.dispatchEvent(new CustomEvent("kscope:last-gpu", { detail: { verb: word } })); }
    catch (e) { /* a listener threw; the record stands */ }
  }
  // `powerCapture`: a Power press, so "rerun last" repeats Power rather than Perf.
  function pressBag(word, powerCapture) {
    const verb = word === "time" ? "run" : word;
    try {
      const p = paramsOf(verb, { timed: word === "time" });
      if (word === "time") timedInto(p, paramsFor("run", Object.assign(stateFor(), { timed: true, powerCapture: powerCapture === true })));
      return p;
    } catch (e) { return null; }
  }
  S.ED = null;         // editor adapter
  S.LANGS = false;     // the two Monaco grammars are registered
  S.FMT = FORMATS[0];  // the format the editor shows
  S.FMT_PICK = "";     // the user's pick for a never-saved default
  // The header module editor: the same editor on <name>.py; never auto-saved, the file may be shared.
  S.HDR = false;
  S.HDR_NAME = "";          // the header the editor holds
  S.HDR_KIND = "";          // where it came from: local | shared
  S.HDR_TEXT = "";          // its saved text
  S.HDR_DIRTY = false;
  S.HDR_DRAFT = {};         // name -> unsaved text, kept across subjects
  const HDR_DRAFT_MAX = 8;  // bounded like every other pane store
  S.HDR_OPENING = false;    // a header read is in flight

  // NOTE answers a verb press (shown on Overview and Plan); PNOTE answers a plan
  // action (Plan only). Pressing a verb clears both.
  Object.assign(S, { PNOTE: "", PNOTE_WHY: "" });
  const setNote = (t, why) => { S.NOTE = t || ""; S.NOTE_WHY = why || ""; };
  const setPlanNote = (t, why) => { S.PNOTE = t || ""; S.PNOTE_WHY = why || ""; };
  // `__sass__` and `__trace_diff__` blocks share one id space in source order, so
  // `block N` means the same to the server. A viewer-only page answers 0.
  function blockCount() {
    try {
      const a = window.AppLive && AppLive.artifact && AppLive.artifact();
      const b = a && a.data && a.data.inline_sass;
      if (!b) return 0;
      return Math.max(0, (+b.blocks || 0) + (+b.diff_blocks || 0));
    } catch (e) { return 0; }
  }

  const warpText = () => {
    if (window.OutputPane && OutputPane.traceWarp) return OutputPane.traceWarp();
    const el = $("edWarp");
    return el ? el.value : "0";
  };
  const itersNow = () => (window.OutputPane && OutputPane.traceIters) ? OutputPane.traceIters() : 1;
  const opsNow = () => !(window.OutputPane && OutputPane.traceOps) || OutputPane.traceOps();
  const revealLaunch = (focus) => {
    if (window.Panes && Panes.setPaneVisible) Panes.setPaneVisible("output", true);
    // Another pane maximised hides the output pane, so an arm from it changed
    // nothing on screen: restore the workspace first. A phone shows one pane.
    const lay = (window.Panes && Panes.layout) ? Panes.layout() : null;
    if (!focus && lay && lay.focused && lay.focused !== "output" && Panes.focusPane)
      Panes.focusPane(document.body.classList.contains("ks-mobile") ? "output" : null);
    if (window.OutputPane && OutputPane.selectTab) OutputPane.selectTab("overview");
    if (focus && window.Panes && Panes.focusPane) Panes.focusPane("output");
  };

  function viewerSubject() {
    const name = (window.LiveEdit && LiveEdit.artifactName)
      ? LiveEdit.artifactName() : null;
    if (!name) return null;
    return { kind: "artifact", name: name,
             fn: ($("func") && $("func").value) || null,
             alias: (window.LiveEdit && LiveEdit.reloadTarget)
               ? String(LiveEdit.reloadTarget() || "").replace(/\.json$/, "") || null
               : null };
  }
  // The artifact on screen (AppLive.artifactIdentity, a new object for each load): setSubject reads the plan again
  // when no read under it has landed (S.PLAN_ARTIFACT) and none is on its way (READ_ARTIFACT).
  const artifactNow = () => (window.AppLive && AppLive.artifactIdentity) ? AppLive.artifactIdentity() : null;
  const stackNow = () => (window.SassEdit && SassEdit.stackSummary)
    ? SassEdit.stackSummary() : null;
  // The editor holds text the last build did not see (only when the pane follows
  // the viewer's own document). A launch then builds first, so no verb runs a
  // stale cubin, and the parameter list is labelled as the last build's.
  function sourceAhead() {
    if (!(window.LiveEdit && LiveEdit.isDirty && LiveEdit.isDirty())) return false;
    if (kindOf(S.SUB) !== "artifact") return false;
    const v = viewerSubject();
    return !!(v && S.SUB && sameSubject(S.SUB, v));
  }
  // Why a GPU press on the kernel on screen builds first, in a few words, or "" when its build is whole. The one check
  // in front of every GPU verb (launchrun.js buildsFirst), whose build is the Build button's own: the source on screen,
  // compiled, then its inline SASS patched in. A reason the page cannot see comes back as the serve's refusal, which
  // the press answers the same way (launchrun.js buildCures).
  function buildFirstWhy() {
    if (sourceAhead()) return "the source changed since the last build";
    if (kindOf(S.SUB) !== "artifact") return "";
    const v = viewerSubject();
    if (!(v && S.SUB && sameSubject(S.SUB, v))) return "";
    // never over a SASS edit of the person's, on the stack or undone, which the build would drop, and never on a
    // kernel this page cannot build (a reference twin, an import): the serve's refusal then stands, as before
    if (window.AppLive && AppLive.inlineSassUnapplied && AppLive.inlineSassUnapplied() &&
        !(window.SassEdit && SassEdit.sassEdits && SassEdit.sassEdits()) &&
        window.LiveEdit && LiveEdit.editable && LiveEdit.editable())
      return "inline SASS is not applied to this build";
    return "";
  }
  // An inline SASS apply that was cancelled, overtaken by a newer build ("stale") or never answered ("response") says
  // nothing wrong about the blocks, and one build cures it, so it does not hold the GPU verbs: a press builds first
  // instead. A block the serve refused (assemble, bind, schedule) or a serve without inline SASS still holds them, so
  // a press never rebuilds into the same error.
  const INLINE_CURED_BY_A_BUILD = ["cancelled", "stale", "response"];
  function inlineCuredByABuild() {
    const f = window.LiveEdit && LiveEdit.inlineSassError ? LiveEdit.inlineSassError() : null;
    return !!(f && INLINE_CURED_BY_A_BUILD.indexOf(f.stage) >= 0);
  }
  // A pinned reference a compare can run: one ref_set calls unrunnable (an inline SASS marker build) is no side
  const refUnrunnable = () => (window.RefCompare && RefCompare.unrunnable && RefCompare.pinned &&
                               RefCompare.pinned() && RefCompare.unrunnable()) || "";
  const refPinned = () => !!(window.RefCompare && RefCompare.pinned && RefCompare.pinned()) && !refUnrunnable();
  const refTwinStated = () => !!(S.SUB && window.RefCompare && RefCompare.statedOf && RefCompare.statedOf(S.SUB.name));
  const refTwinFail = () => (S.SUB && window.RefCompare && RefCompare.twinFail ? RefCompare.twinFail(S.SUB.name) : "") || "";
  const stateBNow = () => {
    const p = window.KPair && KPair.get && KPair.get();
    return (p && (p.b || p.vid)) || null;
  };
  // why "vs reference" is off for the pin, in words, or "" (refPinned() then answers): the pin cannot run. Why the
  // source's reference did not build is "stated"'s own reason (refTwinFail), since a build never pins it.
  const refWhyNot = () => {
    const why = refUnrunnable();
    return why ? "the pinned reference cannot run (" + why + ")" : "";
  };
  // The open kernel's source states a reference (every __sass__ block has an else or __ref__ blocks).
  const refStated = () => {
    const name = S.SUB && S.SUB.name, RC = window.RefCompare;
    if (!name || !RC) return false;
    if (RC.statedOf && RC.statedOf(name)) return true;
    const c = RC.coverageOf ? RC.coverageOf(name) : null;
    return !!(c && (c.state === "else" || c.state === "ref_blocks"));
  };
  // Whether refPinned() answers for this kernel yet (a page without RefCompare never pins).
  const refKnown = () => !(window.RefCompare && RefCompare.known) || RefCompare.known();
  // The build's original is the inline SASS marker build (sassedit.js markerTwinBase), which never runs.
  const markerBase = () => !!(window.SassEdit && SassEdit.markerTwinBase && SassEdit.markerTwinBase());
  // This subject's last compile error (liveedit.js compileError; the build writes the `_live` twin).
  function compileErrNow() {
    const ce = window.LiveEdit && LiveEdit.compileError ? LiveEdit.compileError() : null;
    if (!ce || !S.SUB || kindOf(S.SUB) !== "artifact") return null;
    if (ce.kind === "inline-sass" && inlineCuredByABuild()) return null;
    const base = (n) => String(n || "").replace(/_live$/, "");
    return base(ce.name) === base(S.SUB.name) ? ce : null;
  }
  const gpuOk = () => S.STATE === undefined ? undefined
    : !!(window.Panes && Panes.execAvailable && Panes.execAvailable(S.STATE));
  // A cpu-only server (panes_base.js cpuOnly) offers no GPU verb at all.
  const cpuOnlyNow = () => !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
  // Whether the verb's button shows: the serve's verb_order (uicaps.js). Before its status lands, a cpu-only serve
  // (marked in the shell, panes_base.js cpuOnly) shows build alone, and any other keeps the full list. A visitor's
  // preview on a cpu-only box does too: its recorded status carries no verb_order of this box's.
  const verbShown = (v) => ((S.STATE === undefined || !!(window.Panes && Panes.preview && Panes.preview())) &&
    cpuOnlyNow()) ? v === "build"
    : VERB_ORDER.indexOf(v) >= 0;

  function followViewer() {
    const s = viewerSubject();
    if (s) setSubject(s);
  }

  function setSubject(s) {
    if (!s) return;
    if (sameSubject(S.SUB, s) && subjectKey(S.SUB) === subjectKey(s)) {
      S.SUB = s;
      // The same kernel again (after a build): a plan that could not be generated is asked for again, and a new
      // load of the artifact is read again, because a build can change the kernel's #plan block (a comment, so
      // the cubin may be the same) and the in-file plan on screen must be the newest read's.
      const due = S.PLAN_ARTIFACT !== artifactNow() && !(S.LOADING && READ_ARTIFACT === artifactNow());
      if (due || (planMissing() && !S.LOADING)) loadPlan(); else paint();
      return;
    }
    const renamed = S.SUB && sameSubject(S.SUB, s);
    // Flush an unsaved edit for the old subject: a switch must not lose it.
    if (S.DIRTY && !renamed) {
      if (S.SUB) DRAFTS.set(subjectKey(S.SUB), {
        text: (S.ED && !S.HDR) ? S.ED.getValue() : S.TEXT, why: "" });
      flushSave();
    }
    // A header edit is never written by itself (it may be shared): it stays a draft.
    if (S.HDR) leaveHeader();
    // The old kernel's choices land before the switch; a rename keeps them under the new key.
    saveCapture(true);
    S.SGEN++; S.planWait = null;
    const kept = renamed ? { capture: S.KTCAPTURE, loops: S.KTLOOPSSET ? S.KTLOOPS : null, type: S.KTTYPE,
      marks: S.KTMARKS, gone: S.KTLOOPSGONE } : loadCapture(s);
    S.SUB = s;
    S.KTCAPTURE = kept ? Object.assign({}, kept.capture) : {};
    S.KTLOOPSSET = !!(kept && kept.loops);
    S.KTLOOPS = S.KTLOOPSSET ? kept.loops : loopModeOf(lsGetRaw(LS_LOOPS));
    // The kernel's own keep was removed, or it follows a removed `kt.loops` no keep has replaced yet.
    S.KTLOOPSGONE = S.KTLOOPSSET ? !!kept.gone : LOOPS_GONE_LS && S.KTLOOPSGONE;
    S.KTTYPE = kept ? kept.type : null;
    S.KTMARKS = kept ? kept.marks : undefined;
    S.KTCLASSCUSTOM = S.KTTYPE === "custom"; S.KTCLASSOPEN = false;
    S.KTMARKSOPEN = false; S.KTSAVENAME = ""; S.KTMARKSLAST = null;
    if (renamed) saveCapture(true);
    else if (kept && kept.gone) saveCapture();   // the record now holds `last`, so the note shows once
    S.KTPREVIEW = null; S.KTERROR = ""; S.KTWARN = "";
    // A build can rename this subject while its earlier capture stays on screen. Another kernel's capture fold opens
    // until the tab knows whether it has a capture, as on a first visit, and its engine fold starts closed.
    if (!renamed) {
      Object.assign(S, { KTHAS: null, KTUSEROPEN: null, KTOPEN: true, KTMORE: false });
      if ($("lxKtMore")) $("lxKtMore").open = false;     // the form may be kept, not drawn again
    }
    // the old kernel's read is not this one's (planRead), and loadPlan may start none (no function yet)
    S.LOADING = null;
    S.PLAN = null; S.PLAN_ERR = null; S.SAVE_ERR = ""; S.SAVE_FAIL = ""; S.RESULT = ""; S.TEXT = "";
    S.RESULT_CLOCK = null;
    S.DIRTY = false; setNote(""); setPlanNote(""); S.FMT_PICK = "";
    // a queued press never runs on a kernel it was not queued on; a build's rename keeps it, on the renamed subject
    if (S.QUEUED && renamed) S.QUEUED.sub = s;
    else if (S.QUEUED) { S.QUEUED = null; setNote("queued task dropped: you opened another kernel"); }
    if (S.ED) S.ED.setValue("", true);
    paint();
    loadPlan();
  }

  // Look mode: the plan files are the working copy's. Every write refuses here,
  // the one wire for them; reads still go.
  const LOOK_PLAN_REFUSAL = "looking at an earlier state: the plan is the working copy's, " +
    "read-only here (Back to working, in the state bar, to change it)";
  function planWrite(op, body) {
    const b = body || {};
    if (op === "plan_header_clone") return true;
    if (op === "plan" || op === "plan_header") return b.source != null;
    if (op === "plan_convert" || op === "plan_generate") return !!b.write;
    if (op === "plan_eval") return b.source != null;    // saved before it is evaluated
    return false;
  }
  // Why this subject's plan is read-only, or "": an earlier state in look mode, or a kernel's reference twin
  // (AppLive.twinKernel), whose kernel's builds make it and give it that kernel's plans, so the serve refuses a write
  // to it (part_of_kernel). `name` is the kernel a request names, else the subject's.
  function planFrozen(name) {
    if (lookNow()) return LOOK_PLAN_REFUSAL;
    const n = name || (S.SUB && S.SUB.kind === "artifact" ? S.SUB.name : null);
    const k = n && window.AppLive && AppLive.twinKernel ? AppLive.twinKernel(n) : null;
    return k ? "This is " + k + "'s reference. Each build of " + k + " gives it the same plans, so change them on " +
      k + "." : "";
  }
  // `extra`: Panes.httpPost's, such as the agent's mark (agentMark) on a plan read or save made for a pairing agent
  async function postJson(op, body, extra) {
    const frozen = planWrite(op, body) ? planFrozen(body && body.name) : "";
    if (frozen)
      return lookNow() ? { ok: false, stage: "look", code: "look_read_only", error: frozen }
        : { ok: false, stage: "request", code: "part_of_kernel", error: frozen };
    const t = await Panes.httpPost("api/" + op, body || {}, extra);
    if (!t.sent) return { ok: false, stage: "unreachable", error: "server unreachable" };
    return t.parsed ? t.json
      : { ok: false, stage: "malformed", error: "malformed reply (" + t.status + ")" };
  }

  // No status from the serve: nothing to read or save.
  const apiDead = () => S.STATE === null;
  let LOAD_DUE = false;
  let READ_ARTIFACT = null;   // the artifact the read in flight (S.LOADING) started under

  function loadPlan(opts) {
    opts = opts || {};
    const sub = S.SUB, gen = S.SGEN, artifact = artifactNow();
    let body = planBody(sub);
    if (!body) { S.PLAN = null; S.PLAN_ERR = null; S.PLAN_ARTIFACT = artifact; paint(); return Promise.resolve(); }
    // no serve yet: the status that lands reads it (register's onStatus)
    if (!S.STATE) { LOAD_DUE = true; if (apiDead()) { S.PLAN = null; S.PLAN_ERR = null; paint(); } return Promise.resolve(); }
    // A format only steers the generated default; a file's own format wins on the server.
    const fmt = opts.format || S.FMT_PICK;
    if (fmt) body = Object.assign({ format: fmt }, body);
    body = Object.assign({ comments: S.PLANCOMMENTS }, body);
    // A return to a kernel must read after the save its departure started. Otherwise an older
    // read can arrive after the accepted save dropped its draft and replace the saved editor text.
    const saving = SAVE_READ && SAVE_READ.key === subjectKey(sub) ? SAVE_READ.done : null;
    let plan;     // the plan on screen when the request left: a reply that lands after it is newer than this read
    const post = () => { plan = S.PLAN; return postJson("plan", body, opts.extra); };
    const read = saving ? saving.then(() => gen === S.SGEN ? post() : null) : post();
    const p = read.then((r) => {
      const current = S.LOADING === p;
      if (current) S.LOADING = null;
      if (gen !== S.SGEN || !current || !r) return;
      // A newer reply owns the plan now, even within the same subject generation. It may have left before this
      // load of the artifact, so when no read under the load has landed yet, read again: a reply of any kind never
      // stands in for a read that is due.
      if (S.PLAN !== plan) return artifact !== S.PLAN_ARTIFACT ? loadPlan({ extra: opts.extra }) : undefined;
      S.PLAN_ARTIFACT = artifact;
      if (r && r.ok) {
        // A plain read carries no evaluation, so the same text keeps the one its save or re-evaluation got: a broken
        // plan stays broken through a re-read (a Project action, a header save). Only a failure of the text is
        // carried, and only while on_run says evaluate: under use the serve holds a fresh evaluation of this text
        // (an agent's, a run's), and a failure of the serve's own state (a grant, a signature, an evaluator) was
        // that one reply's news, which the read in front of us has overtaken.
        const ev = S.PLAN && S.PLAN.eval;
        S.PLAN = r; S.PLAN_ERR = null;
        if (!r.eval && String(r.source || "") === S.TEXT && carriesEval(ev, r)) S.PLAN.eval = ev;
        setFormat(formatOf(r));
        S.TEXT = String(r.source || "");
        // A reply after the user started typing must not wipe the editor; under the header it is not the plan's at all.
        const typed = (S.DIRTY && S.ED && !S.HDR) ? S.ED.getValue() : null;
        if (typed !== null && typed !== S.TEXT) {
          S.DIRTY = true;
          if (!S.SAVE_TIMER && !S.SAVING) scheduleSave();
        } else {
          if (!S.HDR) S.DIRTY = false;
          if (S.ED && !S.HDR) S.ED.setValue(S.TEXT, true);
        }
        restoreDraft();
        // Nothing unsaved now (a failed save landed after all): its words are stale and would hold every press.
        if (!S.DIRTY && S.SAVE_FAIL) {
          if (S.SAVE_ERR === "not saved: " + S.SAVE_FAIL) S.SAVE_ERR = "";
          S.SAVE_FAIL = "";
        }
        if (r.generate_error) S.PLAN_ERR = "default plan: " + r.generate_error;
      } else {
        S.PLAN = null;
        S.PLAN_ERR = (r && r.error) || "plan read failed";
      }
      paint();
    });
    S.planStartedAt = performance.now(); S.LOADING = p; READ_ARTIFACT = artifact;
    window.SassEdit?.dropAhead?.();     // a run sent ahead read the plan before this one
    p.finally(() => { if (S.LOADING === p) S.LOADING = null; });
    return p;
  }

  let LOOK_SAVE_DUE = false;
  // The plan saves itself 1 s after typing stops, but never in a visitor's preview: the net stops a plan save, and one
  // it stops within a second of a press asks to sign in (preview.js askIfPressed), even when that press only moved the
  // caret. A press that saves the plan calls flushSave itself, so its save still reaches the net and asks.
  function scheduleSave() {
    if (window.Panes && Panes.preview && Panes.preview()) return;
    if (S.SAVE_TIMER) clearTimeout(S.SAVE_TIMER);
    S.SAVE_TIMER = setTimeout(() => { S.SAVE_TIMER = null; flushSave(); }, 1000);
  }
  // A save reply for a kernel we left: accepted drops its draft, refused keeps it with the reason.
  function settleDraft(sub, text, r) {
    const key = subjectKey(sub), d = DRAFTS.get(key);
    if (!d) return;
    // Only a reply about this exact text speaks for the draft.
    if (d.text !== text) return;
    if (r && r.ok) DRAFTS.delete(key);
    else d.why = (r && r.error) || "refused";
  }
  function restoreDraft() {
    const key = subjectKey(S.SUB), d = DRAFTS.get(key);
    if (!d || S.HDR) return;
    // Typing since the kernel opened is newer than the draft: it wins.
    if (S.DIRTY) return;
    DRAFTS.delete(key);
    if (d.text === S.TEXT) return;
    S.DIRTY = true;
    if (S.ED) S.ED.setValue(d.text, true);
    if (d.why) { S.SAVE_FAIL = d.why; S.SAVE_ERR = "not saved: " + d.why; }
    else if (!S.SAVE_TIMER) scheduleSave();   // flushSave chains behind SAVING
  }
  function flushSave() {
    if (S.SAVE_TIMER) { clearTimeout(S.SAVE_TIMER); S.SAVE_TIMER = null; }
    if (S.SAVING && SAVING_GEN === S.SGEN) return S.SAVING;
    if (S.SAVING) {
      const again = S.SAVING.then(() => flushSave());
      return again;
    }
    const sub = S.SUB, gen = S.SGEN, body = planBody(sub);
    if (!body || !S.DIRTY || apiDead()) return Promise.resolve(S.PLAN);
    // Typed before a look began: the save waits for the working copy, never refused or lost.
    if (lookNow()) { LOOK_SAVE_DUE = true; return Promise.resolve(S.PLAN); }
    // The editor may hold the header: the plan's own text is TEXT.
    const text = (S.ED && !S.HDR) ? S.ED.getValue() : S.TEXT;
    const planWork = {label: "saving + evaluating…", startedAt: performance.now()}; S.planWait = planWork;
    S.planStartedAt = planWork.startedAt; S.STATUS = planWork.label; paintStatus();
    S.SAVE_FAIL = "";
    const failed = (why) => { S.SAVE_FAIL = why; S.SAVE_ERR = "not saved: " + why; };
    // The editor saves drafts broken or not (the verbs hold on st.broken); an agent's broken save is refused.
    const request = postJson("plan", Object.assign({ source: text, format: S.FMT, allow_broken: true },
                                                   body)).catch((e) =>
      ({ ok: false, error: String((e && e.message) || e) }));
    const saving = { key: subjectKey(sub), done: request };
    SAVE_READ = saving;
    request.finally(() => { if (SAVE_READ === saving) SAVE_READ = null; });
    const p = request.then((r) => {
      if (S.SAVING === p) S.SAVING = null;
      if (S.planWait === planWork) S.planWait = null;
      if (gen !== S.SGEN) { settleDraft(sub, text, r); return r; }
      if (r && r.ok) {
        S.PLAN = r; S.PLAN_ERR = null;
        setFormat(formatOf(r));
        if (r.retired) noteRetired(r);
        const now = S.ED ? S.ED.getValue() : S.TEXT;
        S.DIRTY = now !== text;
        S.TEXT = text;
        S.SAVE_ERR = "";       // a failed evaluation is the plan's own state: brokenLine(S.PLAN)
        if (S.DIRTY) scheduleSave();
      } else failed((r && r.error) || "refused");
      paint();
      return r;
    });
    S.SAVING = p; SAVING_GEN = gen;
    window.SassEdit?.dropAhead?.();     // a run sent ahead used the plan this save replaces
    p.finally(() => { if (S.SAVING === p) S.SAVING = null; });
    return p;
  }
  async function evalPlan(by) {
    const sub = S.SUB, gen = S.SGEN, body = planBody(sub);
    if (!body) return null;
    const planWork = {label: "evaluating…", startedAt: performance.now()}; S.planWait = planWork;
    S.planStartedAt = planWork.startedAt; S.STATUS = planWork.label; paintStatus();
    const r = await postJson("plan_eval", body);
    if (S.planWait === planWork) { S.planWait = null; S.STATUS = ""; }
    if (gen !== S.SGEN) return r;
    // eval_by: the note for an evaluation that failed but blocks nothing names the press (serveFailNote)
    if (r && r.subject) S.PLAN = evaluatedPlan(S.PLAN, r, by);
    // the reply's plan carries its evaluation (brokenLine); a reply without one is a refused request
    S.SAVE_ERR = (r && (r.ok || r.subject)) ? "" : "not evaluated: " + ((r && r.error) || "?");
    paint();
    return r;
  }
  async function regenerate() {
    const sub = S.SUB, gen = S.SGEN, body = planBody(sub);
    if (!body) return;
    if (S.HDR) leaveHeader();
    if (((S.PLAN && S.PLAN.exists) || S.DIRTY) &&
        !confirm("Replace the " + ((S.PLAN && S.PLAN.exists) ? "saved" : "edited") +
                 " plan for " + subjectLabel(sub) +
                 " with a fresh default? The current text is lost."))
      return;
    const planWork = {label: "generating…", startedAt: performance.now()}; S.planWait = planWork;
    S.planStartedAt = planWork.startedAt; S.STATUS = planWork.label; paintStatus();
    const r = await postJson("plan_generate", Object.assign(
      { write: true, format: S.FMT, comments: S.PLANCOMMENTS }, body));
    if (S.planWait === planWork) { S.planWait = null; S.STATUS = ""; }
    if (gen !== S.SGEN) return;
    if (r && r.ok) {
      adoptWrittenPlan(r);
      if (r.retired) noteRetired(r);
    } else {
      S.SAVE_ERR = "not generated: " + ((r && r.error) || "refused");
    }
    paint();
  }

  function planChanged(out) {
    const p = out && out.payload;
    return !!(p && typeof p === "object" && (p.plan_changed === true || p.remembered === true));
  }

  function paneEngine(sub) {
    const P = kindOf(sub) === "project" ? window.ProjectPane : null;
    return (P && typeof P.dispatch === "function") ? P.dispatch.bind(P) : null;
  }

  function arm(subject, verb, opts) {
    opts = opts || {};
    if (verb && VERBS[verb]) S.LASTVERB = verb;
    setSubject(subject);
    if (opts.reveal !== false) revealLaunch(!!opts.focus);
    return S.LOADING || Promise.resolve();
  }

  S.KTFOCUS = null;            // a control to focus after the next wiring
  S.KTSAVENAME = "";           // the Custom… list's type name, while typed
  S.KTMARKSOPEN = false;       // the ⚑ list is open
  S.KTWARPFILTEROPEN = false;  // the compact SM / CTA filter list

  paintMarks = () => {
    paintMarksControl();
    if (S.KTSYNCCLASSES) S.KTSYNCCLASSES();
    const row = $("lxKtTimeItem");
    if (row) setHint(row.querySelector(".lx-kt-help"), ktimeTypeHint());
    // A new list may make the plan on screen an earlier one.
    paintKtimePreview();
  };
  S.ktimeChanged = () => {};
  S.syncSectionsField = () => {};
  // The SASS pane draws the sections (sassmarks.js), so it hears of each change.
  S.SECTIONS_SAID = "";
  S.KTMARKSLAST = null;           // the ⚑ list's choice before a toggle off: {sub, marks}

  // The last verb pressed, or run after a build (a build does not launch the plan). With no GPU here (none connected,
  // or a cpu-only server) every verb that runs is grey, so it is build, the one that works, also
  // while a plan edit holds build back for a moment; an imported kernel, which never builds here, keeps run. A
  // visitor's preview on a GPU box greys no verb (launchrun.js blocked), so it keeps run there.
  function enterVerb() {
    if (!S.SUB) return S.LASTVERB;
    const noGpu = cpuOnlyNow() || (!(window.Panes && Panes.preview && Panes.preview()) && gpuOk() === false);
    // T.importedSub: launchrun.js's, on T once the parts are made
    if (noGpu && hasVerb(S.SUB, "build") && !(T.importedSub && T.importedSub(S.SUB))) return "build";
    if (hasVerb(S.SUB, S.LASTVERB) && S.LASTVERB !== "build") return S.LASTVERB;
    return hasVerb(S.SUB, "run") ? "run" : verbsFor(S.SUB)[0];
  }
  function ctrlEnter() {
    if (!S.SUB) return;
    if (S.HDR) { saveHeader(); return; }   // the editor holds the header
    S.LASTVERB = enterVerb();
    launch(S.LASTVERB);
  }

  function register() {
    S.HOST = $("launchBody");
    if (!S.HOST || !window.Panes) return;
    ensureCss();
    // No pane of its own: the output pane registers the `launch` tab.
    paint();
    // each status as it lands: a plan read that waited for the serve goes once it has answered
    if (Panes.onStatus) Panes.onStatus(() => {
      if (LOAD_DUE) { LOAD_DUE = false; loadPlan(); }
      paint();
    });
    if (window.Boundary && Boundary.onCatalog) Boundary.onCatalog(() => paint());
    document.addEventListener("kscope:subject", (e) => {
      // Phase "prepare" fires before the function selector fills: following then adopts a stale function.
      if (e && e.detail && e.detail.phase === "prepare") return;
      followViewer();
      if (LOOK_SAVE_DUE && !lookNow()) { LOOK_SAVE_DUE = false; scheduleSave(); }
    });
    document.addEventListener("kscope:stack", () => paint());
    document.addEventListener("kscope:nokernel", () => {
      if (S.NOTE === NOKERNEL_NOTE) setNote("");
      paint();
    });
    // An imported kernel gained a launch or was rebuilt: read the plan again.
    window.addEventListener("kscope:import-changed", () => {
      if (!importedSub(S.SUB)) return;
      if (!S.LOADING) loadPlan(); else paint();
    });
    document.addEventListener("kscope:ref", () => paint());
    document.addEventListener("kscope:pair", () => paint());
    // On a long function the SASS pane selection is the section a capture needs (sasssection.js), so a new
    // selection may enable or disable one.
    document.addEventListener("kscope:sass-pick", () => { if (window.SassSection && SassSection.state()) paint(); });
    // A plan the serve refuses (on_run refuse) is granted or re-trusted outside this page: an agent's plan_trust
    // (MCP, human-only) or the serve's settings. The page cannot see those, so it reads the plan again when the
    // window comes back (focus, or the tab turning visible) while the verbs are grey for it, and they follow the
    // serve without a reload.
    const rereadRefused = () => {
      // (a visitor's preview: nothing outside it changes, so a tab coming back asks nothing)
      if (S.LOADING || S.DIRTY || S.HDR || apiDead() || !planRefusal(S.PLAN) || Panes.preview()) return;
      loadPlan();
    };
    window.addEventListener("focus", rereadRefused);
    document.addEventListener("visibilitychange", () => { if (document.visibilityState === "visible") rereadRefused(); });
    document.addEventListener("kscope:ktime-marks", () => { if (!apiDead()) refreshMarks(true); });
    for (const ev of ["kernelscope:active-sass", "kernelscope:prepatch-view", "kernelscope:patch-peek"])
      window.addEventListener(ev, () => paintLoopsLegend());
    document.addEventListener("kscope:output-tab", (e) => {
      if (!e || !e.detail || e.detail.tab !== "ktime") return;
      paintLoopsLegend();
      if (!apiDead() && $("lxKtOptions") && $("lxKtOptions").open) refreshMarks();
    });
    if (window.LiveEdit && LiveEdit.onDirty) LiveEdit.onDirty(() => paint());
    document.addEventListener("kscope:build-record", () => paintBuildChip());
    document.addEventListener("kscope:compile-state", () => paint());
    document.addEventListener("kscope:loop", () => paint());
    document.addEventListener("kscope:inline-sass-patching", () => paint());
    document.addEventListener("kscope:project-built", () => {
      if (planMissing() && !S.LOADING) loadPlan();
    });
    const fsel = $("func");
    if (fsel) fsel.addEventListener("change", followViewer);
    window.addEventListener("beforeunload", () => { if (S.DIRTY) flushSave(); });
    // A capture choice reaches the record 250 ms after the last change; flush it as
    // the page goes, or a reload loses the last change.
    window.addEventListener("pagehide", () => { if (KTSAVETIMER) saveCapture(true); });
    followViewer();
    window.OutputPane?.refreshOverview();
  }

  Object.assign(T, { $, API, HDR_DRAFT_MAX, LOOK_PLAN_REFUSAL, MARKS_WAIT_MS, apiDead,
    blockCount, blocksLabel, captureChanged, compileErrNow, ctrlEnter, enterVerb,
    evalPlan, flushSave, gpuOk, cpuOnlyNow, verbShown, itersNow, opsNow, ktimeClassControl, ktimeMarksWhy, ktimePoints,
    livePreview, loadPlan, markPlaced, marksDecision, marksInfo, marksParamNow, marksQuery, planFrozen,
    marksRead, marksSignature, markerBase, paneEngine, planChanged, postJson, pressBag, previewStale,
    recordPress, refKnown, refPinned, refStated, refWhyNot, refTwinStated, refTwinFail, stateBNow,
    expectedNow: () => S.EXPECTED, traceRefNow: () => S.TRACE_REF !== false, refreshKtimeBlocks, refreshMarks, regenerate,
    revealLaunch, sassBlockCount, sassBlocksWhy, saveCapture, scheduleSave,
    setNote, setPlanNote, sourceAhead, buildFirstWhy, inlineCuredByABuild, stackNow, typeIsMarks, viewerSubject, warpText });
  Object.assign(T, LaunchParts.ktime(S, T));
  Object.assign(T, LaunchParts.run(S, T));
  Object.assign(T, LaunchParts.edit(S, T));
  Object.assign(T, LaunchParts.paint(S, T));
  const { adoptWrittenPlan, NOKERNEL_NOTE, backToPlan, blocked, cancelHtml, cancelInflight,
    cloneHeader, ensureCss, flyingVerb, headerNow, importedSub, ktimeTypeHint, launch,
    leaveHeader, lookNow, marksRiding, marksRidingOf, noteRetired, openHeader, paint,
    paintBuildChip, paintKtimePreview, paintLoopsLegend, paintMarksControl, paintStatus,
    paintTabActions, paramsOf, planMissing, saveHeader, selFormatValue, setFormat, setHint,
    setKtimeHasCapture, setKtimeAllOpen, setKtimeSettingsOpen, setSections, stateFor, switchFormat, timedInto } = T;
  API.register = register;
  API.launch = launch;
  API.runOn = T.runOn;
  API.ensureBuilt = T.ensureBuilt;   // a surface with a GPU request of its own builds first, as a press does
  API.paintTabActions = paintTabActions;
  API.busyWord = T.rowBusyWord;   // what keeps the tab's verbs grey for now (a run out, a build), or ""
  API.paintBusy = paint;
  API.paintLoopsLegend = paintLoopsLegend;
  API.setKtimeSettingsOpen = setKtimeSettingsOpen;
  API.setKtimeHasCapture = setKtimeHasCapture;
  API.setKtimeAllOpen = setKtimeAllOpen;
  API.ktimeSettingsState = () => ({ open: S.KTOPEN, has: S.KTHAS, user: S.KTUSEROPEN });
  API.actionVerbs = () => Object.entries(VERBS).map(([verb, v]) => ({ verb, label: v.label }));
  API.arm = arm;
  API.setSubject = setSubject;
  API.subject = () => S.SUB;
  API.generation = () => S.SGEN;
  API.verb = () => S.LASTVERB;
  // what the pane sends for a pairing agent carries the agent's mark, so it goes behind people's own work
  const agentMark = () => (window.KSession && KSession.agentMark ? KSession.agentMark() : undefined);
  API.refreshPlanForAgent = async () => {
    if (S.DIRTY || S.SAVING || S.SAVE_TIMER) throw new Error("Save the launch plan edits before an agent request");
    await loadPlan({ extra: agentMark() });
    return S.PLAN;
  };
  // An agent's plan through its go file (pairloop.js): with no source, the plan of the kernel on screen, explained, as
  // the pane reads it; with a source, that text saved as its plan (refused when broken), then shown here. A save
  // refuses while the person has unsaved edits here, so neither overwrites the other.
  API.planForAgent = async (source) => {
    const body = planBody(S.SUB);
    if (!body) throw new Error("No kernel is open in the Launch pane");
    if (source == null) return postJson("plan", Object.assign({ comments: true }, body), agentMark());
    if (S.DIRTY || S.SAVING || S.SAVE_TIMER)
      throw new Error("the person has unsaved launch plan edits in the Launch pane");
    const r = await postJson("plan", Object.assign({ source: String(source), format: "toml" }, body), agentMark());
    await loadPlan({ extra: agentMark() });
    return r;
  };
  API.refresh = () => { followViewer(); if (S.SUB) loadPlan(); paint(); };
  API.paramsOf = paramsOf;
  API.paramsFor = (verb, state) => paramsFor(verb, { powerCapture: false, ...state });
  // Why a Run ({timed: false}) or Perf ({timed: true}) of the kernel on screen cannot compare as its chooser says, in
  // #lxCmpWarn's words, or "": an armed run, an Apply's run and a build's early run refuse as a press does
  API.compareRefusal = (opts) => T.compareRefusal(opts);
  // Whether such a Run or Perf compares against a pin not read yet, so it waits for the read before compareRefusal can
  // answer (an Apply's run follows the Apply rather than ride it, and waits there)
  API.comparePinUnread = (opts) => T.comparePinUnread(S.SUB, "run", opts);
  // An armed run's or an Apply's Run ({timed: false}) or Perf ({timed: true}) refused for its compare: #lxCmpWarn's Run
  // alone then repeats that verb, as it does for a press
  API.noteCompareRefused = (opts) => T.noteCompareRefused(S.SUB && S.SUB.name, !!(opts && opts.timed));
  // the kernel's compare choice ("none", "ref", "stated", "original" or "stateB"), whether or not it can be used now
  API.compareChosen = () => compareChoice(stateFor());
  // the plan op's `update` written into the TOML plan on screen -> {ok, error} (the Timing tab's Perf & power settings)
  API.updatePlan = (update, madeOn) => T.updatePlan(update, madeOn);
  API.planGen = () => T.planGen();
  // The GPU the open kernel's launch plan pins (its resolved gpu_type), for the kernel `name` only. Every run of a
  // pinned kernel lands there, so its build targets it too (liveedit.js archTarget, boundary.js nextBuild): a build
  // for the picker's GPU would make a cubin the pinned GPU may not load. While this pane has not yet loaded
  // that kernel's plan (it follows the viewer), the build follows the picker (a build waits for a read in flight,
  // planRead); launchpaint.js says when it changes. A project row answers for its target's artifact, which the source
  // pane builds: the project's Run resolves that row's plan GPU too, and a build for the picker's GPU was
  // rebuilt by the next Run.
  const aimsAt = (name) => {
    const sub = S.SUB;
    return !!(name && sub && (sub.name === name || kindOf(sub) === "artifact" && sub.alias === name));
  };
  API.pinnedGpu = (name) => {
    const r = S.PLAN && S.PLAN.resolved;
    const gt = r && typeof r.gpu_type === "string" && r.gpu_type ? r.gpu_type : null;
    return gt && aimsAt(name) ? gt : null;
  };
  API.allowedArches = (name) => {
    const r = S.PLAN && S.PLAN.resolved;
    const aa = r && Array.isArray(r.allowed_arches) && r.allowed_arches.length ? r.allowed_arches : null;
    return aa && aimsAt(name) ? aa : null;
  };
  // The plan read in flight for the kernel `name`, else null (livebuild.js dispatch).
  API.planRead = (name) => S.LOADING && aimsAt(name) ? S.LOADING : null;
  API.planPending = () => !!(S.SUB && S.STATE !== null && !S.PLAN && !S.PLAN_ERR);
  // The reference pin an inline SASS build's compare follows is still being read (launchpaint.js pinRead): the plan
  // line waits for it, and so does the save line's chip (outputpane_insass.js).
  API.pinRead = () => !!(T.pinRead && T.pinRead());
  API.ktimeClocksText = (req) => ktimeClocksText(req,
    marksRidingOf(req && req.points && typeof req.points === "object" ? req.points.marks : undefined));
  API.LOOP_MODES = LOOP_MODES;
  API.ktimeLoops = () => S.KTLOOPS;
  API.ktimeSections = () => ktimeSectionsOf(S.KTCAPTURE.points);
  API.ktimeSectionsKey = () => JSON.stringify(ktimeSectionsOf(S.KTCAPTURE.points)) + "\u0001" + (S.SUB ? subjectKey(S.SUB) : "");
  API.ktimeSectionAdd = (first, last) => {
    if (!S.SUB || !hasVerb(S.SUB, "ktime")) return "no Warp timeline capture for this kernel";
    setSections(ktimeSectionsChange(S.KTCAPTURE.points,
      first + (last && last !== first ? "-" + last : ""), null));
    return "";
  };
  API.ktimeSectionRemove = (text) => {
    setSections(ktimeSectionsChange(S.KTCAPTURE.points, null, text));
  };
  API.ktimeSectionsClear = () => setSections("");
  // null = the serve's GET /api/ktime_marks; tests put a fixture here.
  API.setMarksSource = (fn) => {
    MARKS_SOURCE = typeof fn === "function" ? fn : null;
    S.MARKS = null; MARKS_READ = null; MARKS_LAST.clear();
    return refreshMarks(true);
  };
  API.refreshMarks = (force) => refreshMarks(!!force);
  API.ktimeCaptureState = () => ({ capture: Object.assign({}, S.KTCAPTURE), loops: S.KTLOOPS,
    loopsSet: S.KTLOOPSSET, loopsGone: S.KTLOOPSGONE, type: S.KTTYPE, marks: S.KTMARKS, changed: captureChanged(),
    marksParam: marksParamNow() });
  API.blocked = blocked;
  // the state the run gates read (launchrun.js stateFor): the Sweep tab keeps only its subject, GPU and build gates
  // for a sweep that leaves the kernel on screen out
  API.gateState = () => stateFor();
  // whether the kernel on screen is an imported one (launchrun.js importedSub), whose verbs replay a captured launch
  API.imported = () => importedSub(S.SUB);
  API.note = () => S.NOTE;
  API.ready = () => S.PENDING || S.SAVING || S.LOADING || Promise.resolve();
  // true when ready() would not wait and no typed plan waits for its save: no preview, plan save or plan load is
  // out or due (livearmed.js runAhead)
  API.settled = () => !(S.PENDING || S.SAVING || S.LOADING || S.SAVE_TIMER);
  // An internal leg may borrow its own press; every other caller sees the row as busy.
  API.isBusy = (press) => S.BUSY && !(press && S.INFLIGHT?.cancel_id === press);
  // The press queued behind this pane's own, {verb, power}, else null (launchrun.js press).
  API.queued = () => S.QUEUED ? { verb: S.QUEUED.verb, power: S.QUEUED.power } : null;
  // The kernel the panel's GPU op is on, else null (idle, or an op that names none: a plan preview, a bench pair).
  // app_state.js undoStep waits for an op on the kernel's family, which holds its lane on the serve.
  API.busyKernel = () => (S.BUSY ? (S.INFLIGHT?.sub?.name ?? S.HOLD_INFO?.name ?? null) : null);
  // `press` keys the busy line's clock: a new press restarts it, the build-first chain's fire keeps it.
  API.busyInfo = () => (S.BUSY && S.INFLIGHT)
    ? { verb: flyingVerb(), name: S.INFLIGHT.request?.name || (S.INFLIGHT.sub && S.INFLIGHT.sub.name) || null,
        press: S.INFLIGHT.cancel_id || null,
        op: S.INFLIGHT.request?.op || null, req_id: S.INFLIGHT.request?.req_id || null }
    : (S.BUSY && S.HOLD_INFO) ? Object.assign({}, S.HOLD_INFO) : null;
  API.requestSent = (cancelId, facts, primary) => {
    if (S.BUSY && S.INFLIGHT && cancelId === S.INFLIGHT.cancel_id) S.INFLIGHT.request = facts;
    else if (S.BUSY && S.HOLD_INFO && primary) Object.assign(S.HOLD_INFO, facts);
  };
  API.cancelHtml = () => (S.BUSY && S.INFLIGHT) ? cancelHtml(S.INFLIGHT) : "";
  API.cancel = cancelInflight;
  API.buildLanded = (press) => {
    if (press && S.INFLIGHT?.cancel_id === press) { setNote(""); paint(); }
  };
  API.cancelChain = (el) => {
    const cid = el && el.dataset ? el.dataset.cid : "";
    if (!cid || el.dataset.sent) return false;
    el.dataset.sent = "1";
    el.classList.add("ed-cancelling");
    KElapsed.show(el, "cancelling…", true, performance.now(), { spinner: false });   // the line's spinner turns already
    window.KBusy?.update("exec", {});
    // a chain step still waiting to be sent is never sent (livearmed.js pressCancelled)
    if (typeof document !== "undefined") document.dispatchEvent(new CustomEvent("kscope:press-cancel", { detail: { cid } }));
    const giveBack = () => {
      // A phase may have copied the link while the cancel request was out.
      [el, ...document.querySelectorAll(".ed-cancel[data-cid]")].forEach(link => {
        if (link.dataset.cid !== cid) return;
        delete link.dataset.sent; link.classList.remove("ed-cancelling"); link.textContent = "cancel";
      });
      window.KBusy?.update("exec", {});
    };
    Panes.httpPost("api/cancel", { cancel_id: cid }).then((t) => {
      const j = t && t.parsed ? t.json : null;
      // blocks_future false: the tombstone cap is full and a later leg would not be refused; give the link back.
      if (!t || !t.ok || !j || j.ok !== true || j.blocks_future === false)
        giveBack();
    }, giveBack);
    return false;
  };
  // `info` ({verb, name}): what the hold runs when it is a GPU op, for busyInfo.
  // Release with true only when another step takes the row in the same task.
  API.holdBusy = (word, info) => {
    if (S.BUSY) {
      if (!info?.press || info.press !== S.INFLIGHT?.cancel_id) return null;
      S.BUSY_WORD = String(word || "running"); paint();
      return S.INFLIGHT.borrow();  // a failed build still waits for any capture already in flight
    }
    S.BUSY = true; S.BUSY_WORD = String(word || "running");
    const mine = ++S.BGEN;
    const clock = window.BuildProfile?.clockId?.();
    S.HOLD_INFO = info && info.verb
      ? Object.assign({ verb: String(info.verb), name: info.name || null }, info.actor ? { actor: String(info.actor) } : {})
      : null;
    paint();
    let done = false;
    return (handoff) => {
      if (done) return;
      done = true;
      const finish = () => {
        if (mine === S.BGEN) { S.BUSY = false; S.BUSY_WORD = ""; S.HOLD_INFO = null; paint(); }
        if (window.KBusy) KBusy.update("exec", {});
        if (!handoff) window.KBusy?.flush?.();
      };
      if (!handoff && window.OutputPane?.afterResultsSettled) OutputPane.afterResultsSettled(finish, clock);
      else finish();
    };
  };
  API.lastGpuVerb = () => (LASTGPU ? LASTGPU.verb : "");
  API.lastGpu = () => (LASTGPU ? JSON.parse(JSON.stringify(LASTGPU)) : null);
  // the step a press's build arms: the source strip's (liveedit.js armedNow)
  API.armedMode = () => LiveEdit.armedMode(false);
  API.warp = () => parseWarp(warpText());
  API.reveal = revealLaunch;
  API.inputBody = (L) => (L && L.input) ? { pattern: L.input } : null;
  API.plan = () => S.PLAN;
  // When the plan read out now was asked (the clock of a wait on it), or null when no read is out.
  API.planReadStartedAt = () => (S.LOADING ? S.planStartedAt : null);
  // Why the last plan read failed, in words, or null (with no plan, the read failed: the plan could not be read).
  API.planError = () => S.PLAN_ERR;
  // For a caller on another artifact (refcompare.js): the plan's refusals do not apply, a missing GPU does.
  API.gpuRefusal = () => {
    if (cpuOnlyNow()) return CPU_ONLY_REFUSAL;
    if (gpuOk() !== false) return "";
    const why = stateFor().gpuWhy;
    return why ? "a GPU \u2014 " + why : NOGPU_REFUSAL;
  };
  API.savePlan = flushSave;
  API.header = () => headerNow();
  API.headerOpen = () => S.HDR;
  API.openHeader = openHeader;
  API.saveHeader = saveHeader;
  API.cloneHeader = cloneHeader;
  API.backToPlan = backToPlan;
  API.format = () => S.FMT;
  API.switchFormat = switchFormat;
  API.esc = esc;
  if (typeof module === "object" && module.exports) module.exports = API;
  window.LaunchPanel = API;
})();
