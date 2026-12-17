"use strict";
// window.PairLoop: the pair protocol v2 (kscope-pair@2, docs/PAIR_LOOP.md "The protocol"). The pure protocol logic
// lives in webui/pairloop_logic.js; this file binds page state, LiveEdit, the history ring, and the DOM/folder loop.
(function () {
  const PL = (typeof window === "object" && window.PairLoopLogic) ||
    (typeof module === "object" && module.exports ? require("./pairloop_logic.js") : null);
  const {
    logic, Folder, ResultGpu, AGENT_MARK, LATEST, RES, SASS_LEGEND, VERSION_RE,
    addWhy, cyrb53, focusText, has, listOf, pick, same, short, whyOf,
  } = PL;
  const {
    KINDS, STEP, normKind, previewWhy, kindOfStep, allowedOf, allowedText, parseGo, plan, startState, pcText, focusOf,
    digest, idOf, launchOf, sameLaunch, basisOf, baselinesAfter, historyName, ringTrim, ringOwn, ringKeep,
    codeVersion, unifiedDiff, editedBy, humanDiffOf, stateDoc, STATE_KEYS, EXTRA_KEYS, pairFiles, sayOf,
    agentBase, changedLines, opcode, GET_KINDS, getKind, planPath, pageResult, resultBase, resultFiles,
    PAGE_BYTES, checkRows, blockEntry, sassListing, NOT_ALLOWED, ADD_WHY, RESERVED, addRefusals, addAnswer,
  } = logic;
  const API = { logic };
  if (typeof module === "object" && module.exports) module.exports = API;
  if (typeof window === "undefined") return;

  // ================================================================== the page
  const STATE = "kscope-state.json", EXTRA = "kscope-extra.json", HIST = "kscope-history";
  const LE = () => window.LiveEdit || null;
  const FW = () => window.FileWatch || null;
  const setting = (id) => (window.KSettings ? KSettings.get(id) : undefined);
  const agentOn = () => setting("pair.agent") !== false;
  // Every kind until the person switches one off (settings_schema.js pair.allow). Keep saved GPU choices when
  // visiting a CPU studio, but only apply them on a GPU server.
  const ALLOW_DEFAULT = "time, ktime, ncu, sass_trace, cuda_trace";
  const allowedNow = () => (agentOn() && !window.Panes?.cpuOnlyNow?.() ? allowedOf(setting("pair.allow") ?? ALLOW_DEFAULT) : []);
  const modeNow = () => (setting("pair.mode") === "cheap" ? "cheap" : "fast");
  const norm = (t) => String(t == null ? "" : t).replace(/\r\n?/g, "\n");
  const basename = (p) => { const s = String(p == null ? "" : p); return s.slice(Math.max(s.lastIndexOf("/"), s.lastIndexOf("\\")) + 1); };
  const sleep = (ms) => new Promise(r => setTimeout(r, ms));

  const sessions = new Map(); // Document comparisons live only for this page session.
  let P = null;              // the pair of the document on screen, or null
  let closing = Promise.resolve();   // the last write of the pair the page left (detach)
  let pairing = null;                // the pair being attached, its folder's state not read back yet
  let attachGen = 0;                 // each attach and detach moves it on: an attach that waited past one stops
  let checking = 0;                  // an attach comparing its folder with the pair's (sameDir): its attachGen
  const DONE = ["done", "refused", "cancelled", "stopped", "superseded"];

  function fresh(dir, doc) {
    return { dir, doc, workspace: window.AppLive?.artifact?.()?.data?.workspace || null, seq: 0, requests: Object.create(null), order: [], seen: new Set(), latest: {}, queue: [],
             sourceChanges: [], sourceChangeSeq: 0,
             active: null, waiters: [], lastV: null, base: null, lastApplies: 0, files: null,
             n: 0, lastHumanN: 0, lastAgentN: 0, sinceN: 0,
             versions: new Map(), edits: [], humanBase: null, baseWarning: null, fileNames: {}, synced: {}, notice: null, refreshTimer: 0,
             names: new Set(), written: [],
             // each file's text as the last extra file on disk names it, and the folder text the page last wrote back
             // or read as the agent's view ("<hash>@<modification time>"): the file watch writes a text back only once
             // it is published, and a reload tells that folder text from an agent's change (ownBack)
             published: {}, wroteBack: {}, backHash: {},
             sinceAgent: null, builtVersion: null, humanFocus: null, conflicts: [], history: null, previous: null,
             baselines: [], goError: null, histQueue: [], writing: false, again: false, flushing: null,
             timer: 0, pubTimer: 0, ready: null, closing: false, held: [], refused: null, dropped: [],
             error: null, writtenAt: null, reported: null, reportedAt: 0, sent: null, fails: 0, retryAt: 0,
             resting: false, reporting: false, backs: 0, lost: false,
             served: new Map(), resumed: null, lastState: null, beatAt: 0, lastBy: Object.create(null),
             adding: null };              // the files a go's add saved, {name: text}, each until its tab arrives (refresh)
  }

  // ------------------------------------------------------------------ the code now
  // The file names the agent knows: a watched file's own name for its tab, else the tab's path.
  function fileName(path) {
    const fw = FW(), tab = path === "" && fw && fw.mainTab ? fw.mainTab() : path;
    const row = fw && fw.nameOfTab ? fw.nameOfTab(tab) : null;
    return row || tab || "main";
  }
  // The SASS lines the person selected for the agent (sasspick.js), each source line by the folder's name for its
  // file. max: the lines described in full (the state keeps sasspick's LINES_MAX, get ["selection"] all of them).
  function selectionOf(max) {
    if (!window.SassPick) return null;
    const name = (f) => (typeof f === "string" && f ? fileName(f) : f);
    const sel = SassPick.view({ max, fileName: name });
    // lines of NVRTC's preview say so, as the pane's chip does for the person
    const why = sel && previewWhy(shownArtifact());
    return why ? Object.assign(sel, { preview: why }) : sel;
  }
  const shownArtifact = () => (window.AppLive && AppLive.artifact ? (AppLive.artifact() || {}).data : null) || null;
  function codeNow(p) {
    const le = LE();
    const w = le && le.workingTexts ? le.workingTexts({ project: true }) : null;
    if (!w || !w.files) return null;
    const out = {}, names = {}, renames = {};
    for (const path of Object.keys(w.files)) {
      const name = fileName(path);
      names[path] = name;
      if (p && has(p.fileNames, path) && p.fileNames[path] !== name) renames[p.fileNames[path]] = name;
      out[name] = norm(w.files[path]);
    }
    if (p) {
      // A folder can attach after the first sample. Its names change the protocol's paths, not the code's author.
      const remapped = new Map();
      const rename = files => {
        if (!files || !Object.keys(renames).length) return files;
        if (!remapped.has(files)) remapped.set(files, Object.fromEntries(Object.entries(files).map(([name, text]) =>
          [has(renames, name) ? renames[name] : name, text])));
        return remapped.get(files);
      };
      p.files = rename(p.files); p.humanBase = rename(p.humanBase); p.synced = rename(p.synced);
      if (p.files && Object.keys(renames).length) p.lastV = codeVersion(p.files);
      for (const s of p.versions.values()) s.files = rename(s.files);
      for (const e of p.edits) { e.from = rename(e.from); e.to = rename(e.to); }
      p.fileNames = names;
    }
    return out;
  }
  // The version now; a change is the agent's when the watch just applied disk text and every file is in sync with it,
  // or when the watch says so (`by`: its batch applied disk text and nothing else, see filewatch.js inBatch).
  function refresh(p, by0) {
    if (!p) return;
    const files = codeNow(p);
    if (!files) return;
    const v = codeVersion(files);
    const le = LE();
    if (le && le.isDirty && le.isDirty() === false && !window.AppLive?.artifact?.()?.data?.unbuilt) {
      p.builtVersion = v;
      noteServed(p, v);
    }
    if (v === p.lastV) return;
    const fw = FW(), applies = fw && fw.diskApplies ? fw.diskApplies() : 0;
    // After a reload the editor opens on the store's text, and the folder's text then lands (restore): the code the last
    // publication showed comes back, which nobody just edited. A change on top of that picture is measured from it.
    const resumed = p.lastV == null ? null : p.resumed;
    if (resumed) p.resumed = null;
    let changed = p.files ? Object.keys(files).filter(f => files[f] !== p.files[f]) : [];
    // A file a go's add made, arriving as a source tab (addFiles), is the agent's change of its own, with the text the
    // add saved, whatever else changed in the same look. The rest is judged below as any change is, and so is what
    // the tab holds beyond the saved text: the person typed in it before this look.
    const arrived = [], saved = {};
    for (const f of p.adding && p.files ? Object.keys(p.adding) : []) {
      if (!has(files, f)) continue;
      if (!has(p.files, f)) { arrived.push(f); saved[f] = p.adding[f]; }
      delete p.adding[f];
    }
    if (p.adding && !Object.keys(p.adding).length) p.adding = null;
    if (arrived.length) {
      const mid = Object.assign({}, p.files, saved);
      for (const f of arrived) p.lastBy[f] = "agent";
      p.n++;
      p.edits.push({ n: p.n, by: "agent", from: p.files, to: mid });
      p.humanBase = agentBase(p.humanBase || p.files, p.files, mid);
      p.lastAgentN = p.n;
      p.files = mid;
      changed = changed.filter(f => files[f] !== mid[f]);
    }
    const by = arrived.length && !changed.length ? null        // (nothing changed but the files that arrived)
      : p.lastV == null ? "base" : resumed && resumed.version === v ? "resumed"
      : by0 === "agent" ? "agent"
      : (applies !== p.lastApplies && fw && fw.inSync && fw.inSync() ? "agent" : "human");
    p.lastApplies = applies;
    if (by) p.n++;
    if (p.files) {
      if (by === "agent") p.edits.push({ n: p.n, by, from: resumed ? resumed.files : p.files, to: files });
      if (by === "agent") p.humanBase = agentBase(p.humanBase || p.files, resumed && resumed.held ? resumed.files : p.files, files);
      // with no edit of the person's held back, the code the agent saw is simply the agent's view again
      if (by === "resumed" && !resumed.held) p.humanBase = files;
    }
    // a file's held text is spent once that file changes, whoever changed it (its landing, or the person's typing)
    if (p.personHeld) for (const f of changed) delete p.personHeld[f];
    if (by === "human") {
      // an undo (the editor's own, boot) in a file whose last change was the agent's takes back that change, not the
      // person's own typing: say so
      if (p.undoing && changed.length && changed.every(f => p.lastBy[f] === "agent")) tookBack();
      p.lastHumanN = p.n;
    } else if (by === "agent") p.lastAgentN = p.n;
    for (const f of changed) p.lastBy[f] = by;
    p.undoing = false;                // the flag of the editor change this was, never of a later change
    p.lastV = v; p.files = files;
    document.dispatchEvent(new CustomEvent("kscope:human-edits"));
    publish(p);
  }
  function tookBack() {
    agentToast("That took back the agent's change, not your own typing. Redo (Ctrl/⌘+Shift+Z) puts it back.");
  }
  // A toast about the agent's doing, unless the toast up offers an action (an Undo), which is the person's to dismiss.
  function agentToast(text) {
    const sb = window.KStateBar;
    if (sb && sb.toast && !(sb.toastState && sb.toastState().action)) sb.toast(text, { kind: "agent" });
  }
  // The serve's saved state of the build on screen, or null: the state the catalog names with the cubin on screen
  // (AppLive.shownVersion checks the hash), so a catalog that has not caught up with a build names nothing rather
  // than the build before. With a SASS patch on, it is the patch's state, so an inline SASS build is timed as
  // patched, never as its marker loops (look_measure.py refuses those).
  function shownState() {
    const A = window.AppLive, le = LE();
    if (!A || !A.shownVersion || (A.look && A.look()) || !le || !le.artifactName || patchPending()) return null;
    let vid = null;
    try { vid = A.shownVersion(le.artifactName(), A.activePatch ? A.activePatch() || 0 : 0); } catch (e) { vid = null; }
    return typeof vid === "string" && vid ? vid : null;
  }
  // An inline SASS build on screen whose patch has not landed: its cubin is the marker build, which no pair can time
  // (look_measure.py marker_twin_not_runnable), and the editor reads clean before the patch ends (livebuild.js clears
  // the dirty state first), so its state is no build of the code yet. app.js inlineSassBuild reads the same fact.
  function patchPending() {
    const A = window.AppLive, le = LE();
    if (!A || !A.isInlineSassBuild || !A.isInlineSassBuild()) return false;
    const name = le && le.artifactName ? le.artifactName() : null;
    return !!(A.isInlineSassPatching && A.isInlineSassPatching(name)) || !(A.activePatch && A.activePatch() > 0);
  }
  // The saved state of each version of the code this pair saw built (go "against"): the first build the version was
  // shown with, so a version always means the build the agent saw when it noted it, and a rebuild of the same source
  // with other compiler settings is the code now, timed against that first build.
  const SERVED_MAX = 200;
  function noteServed(p, v) {
    if (p.served.has(v)) return;
    const vid = shownState();
    if (!vid) return;
    p.served.set(v, vid);
    if (p.served.size > SERVED_MAX) p.served.delete(p.served.keys().next().value);
    if (P === p) publish(p);              // version_ids says so: a time against this version can run (pairTime)
  }
  const BASE_AGE_MS = 60 * 60 * 1000, BASE_BYTES = 16 * 1024 * 1024;
  function remember(p, doc, n, an = p.lastAgentN ?? 0) {
    p.base = doc.base;
    let files = doc.sources;
    for (const snap of p.versions.values()) if (snap.version === doc.version) { files = snap.files; break; }
    p.versions.set(doc.base, { n, version: doc.version, files, at: Date.now() });
    // the first publication after the agent's last change: a base from it on has no change of the agent's after it to
    // replay (setSince). A reload carries it on from the extra file (resumeFrom). `an` is the agent's last change as the
    // publication saw it, so a change that lands while it is written moves it at the next one, and it never goes back.
    // A result written during that write saw the same change, so the earlier of the two is first.
    if (p.agentSeq == null || an > (p.agentN ?? -1)) { p.agentN = an; p.agentSeq = doc.seq; }
    else if (an === p.agentN && doc.seq < p.agentSeq) p.agentSeq = doc.seq;
    pruneVersions(p);
  }
  function pruneVersions(p, current = p.base) {
    let bytes = 0;
    const counted = new Set();
    for (const [id, snap] of Array.from(p.versions).reverse()) {
      if (!counted.has(snap.files)) {
        counted.add(snap.files);
        bytes += Object.entries(snap.files).reduce((n, [f, t]) => n + 2 * (f.length + t.length), 0);
      }
      if (id !== current && (Date.now() - snap.at > BASE_AGE_MS || bytes > BASE_BYTES)) p.versions.delete(id);
    }
    const oldest = Math.min(p.n, ...Array.from(p.versions.values(), s => s.n));
    p.edits = p.edits.filter(e => e.n > oldest);
  }
  function scheduleRefresh(p) {
    if (!p) return;
    clearTimeout(p.refreshTimer);
    p.refreshTimer = setTimeout(() => { p.refreshTimer = 0; if (P === p) refresh(p); }, 150);
  }
  // The agent's base: the person's runs after it are its news; typing after the request is a run of its own.
  function setSince(p, v) {
    pruneVersions(p);
    // A base from before a reload names its code, which restore kept by version. A base pruned for its age is as good
    // as the newest one while the code is its version and no change of the agent's came after it, so it never expires
    // while the person only looks or undoes their own typing. After a change of the agent's it lasts its hour
    // only, while the edits kept for it replay that change: else the agent's change, then the person's undo, then the
    // old base would replay nothing and put the agent's change back. A bare content hash (the state's "version") names
    // no publication, so it is refused: the earliest kept one of those bytes could be after the agent's change.
    const token = /^(.+):(\d+)$/.exec(v), newest = p.versions.get(p.base);
    const unchanged = token && newest && token[1] === newest.version && +token[2] >= p.agentSeq && +token[2] <= p.seq;
    const snapshot = token && (p.versions.get(v) || p.versions.get(token[1]) || (unchanged && newest));
    if (!snapshot) {
      p.baseWarning = !VERSION_RE.test(v) ? "That base is unknown or expired."
        : 'A base is the state\'s "base" ("<version>:<seq>"), not its "version".';
      return false;
    }
    p.baseWarning = null;
    p.humanBase = snapshot.files;
    for (const e of p.edits) if (e.n > snapshot.n && e.by === "agent")
      p.humanBase = agentBase(p.humanBase, e.from, e.to);
    p.sinceAgent = snapshot.version;   // since_agent stays the code's version, whatever form of base named it
    p.sinceN = snapshot.n;
    document.dispatchEvent(new CustomEvent("kscope:human-edits"));
    return true;
  }

  // ------------------------------------------------------------------ the picture
  // The state keeps a short result per kind, so it stays small; the history file of the result keeps it whole.
  // (Only a build has unverified and warnings, and the short one counts the warnings, which a reload reads back as a
  // count. A failed kind keeps the start of its why.)
  const SHORT_KEYS = ["id", "version", "ok", "median_us", "word", "unverified"];
  const shortOf = (e) => Object.assign(Object.fromEntries(SHORT_KEYS.filter(x => e[x] !== undefined)
    .map(x => [x, e[x]])), e.warnings ? { warnings: e.warnings.length ?? e.warnings } : {},
    typeof e.why === "string" ? { why: e.why.slice(0, 200) } : {});
  function requestsDoc(p, base, whole) {
    const out = Object.create(null);            // an id like "__proto__" stays an id
    for (const id of p.order) {
      const R = p.requests[id];
      if (!R) continue;
      out[id] = { state: R.state, mode: R.mode, done: R.done.slice(), pending: R.pending.slice(),
                  refused: Object.assign({}, R.refused), cancelled: R.cancelled.slice() };
      if (R.results) out[id].results = Object.fromEntries(Object.entries(R.results).map(([k, e]) =>
        [k, id === whole ? e : shortOf(e)]));
      if (R.why) out[id].why = R.retry ? retryWhy(p, base, R.retry, R.lost !== false) : R.why;
      if (R.by) out[id].by = R.by;
      if (R.plan) out[id].plan = Object.assign({}, R.plan);
      if (R.files && Object.keys(R.files).length) out[id].files = Object.assign({}, R.files);
      if (R.pages && Object.keys(R.pages).length) out[id].pages = Object.assign({}, R.pages);
      if (R.unfetched && Object.keys(R.unfetched).length) out[id].not_fetched = Object.assign({}, R.unfetched);
      if (R.set) out[id].set = { applied: Object.assign({}, R.set.applied), refused: Object.assign({}, R.set.refused) };
      if (R.add) out[id].add = { added: R.add.added.slice(), refused: Object.assign(Object.create(null), R.add.refused) };
      if (R.now) out[id].now = Object.assign({}, R.now);
      if (R.focus) out[id].focus = Object.assign({}, R.focus);
    }
    return out;
  }
  // What the next Run of `name` compares against and whether it checks the plan's [expected] (docs/PAIR_LOOP.md
  // "launch"), from the launch pane's own bag for that Run (launchrules.js compareOf): the chooser's target ("ref",
  // "stated", "original" or "stateB") while the Run can use it, null while it runs alone (compare off, or a target it
  // cannot use now, which a Run refuses). `expected` is false only while the expected box is unticked over a plan with
  // [expected] outputs.
  function launchCompare(name) {
    const LP = window.LaunchPanel, sub = LP && LP.subject ? LP.subject() : null;
    if (!name || !LP || !LP.paramsOf || !sub || sub.name !== name)
      return { compare_against: null, expected: true };
    let bag = null;
    try { bag = LP.paramsOf("run", { timed: false }); } catch (e) { bag = null; }
    const c = bag ? bag.compare : null;
    const plan = LP.plan ? LP.plan() : null;
    const planExpects = !!(plan && plan.summary && Array.isArray(plan.summary.expected) && plan.summary.expected.length);
    return { compare_against: c == null || c === false ? null : ["ref", "stated", "original"].includes(c) ? c : "stateB",
             expected: !(bag && bag.expected === false && planExpects) };
  }
  function docOf(p, disk, whole) {
    const seq = ++p.seq, base = p.lastV + ":" + seq;
    const diff = unifiedDiff(p.humanBase, p.files, { cap: Infinity });
    const by = diff ? "human" : editedBy(0, p.lastAgentN, p.sinceN);
    const state = stateDoc({
      seq, base, at: Date.now(), kernel: p.doc, version: p.lastV, editedBy: by, sinceAgent: p.sinceAgent,
      humanDiff: diff, files: p.files, baseWarning: p.baseWarning && p.baseWarning + " Read human_diff and the files " +
        "(for a file that not_on_disk names, its text in kscope-extra.json's sources), then send base: " + base + ".",
      conflicts: p.conflicts,
      allowed: allowedNow(), mode: modeNow(), requests: requestsDoc(p, base, whole), latest: p.latest,
      baselines: p.baselines,
      humanFocus: p.humanFocus, history: p.history, previous: p.previous, goError: p.goError,
      settings: window.KSettings && KSettings.agentValues ? KSettings.agentValues() : null,
      humanSelection: selectionOf() });
    // the first publication after the agent's last change, for a reload: this one, when it carries that change
    state.agent_seq = p.agentSeq == null || (p.lastAgentN ?? 0) > (p.agentN ?? -1) ? seq : p.agentSeq;
    state.not_on_disk = Object.keys(p.files || {}).filter(f => !disk || disk[f] !== p.files[f]);
    // what restore reads back: the saved state of each version seen built, and what the person's edits are measured from
    state.version_ids = Object.fromEntries(p.served);
    state.go_read = p.goRead ?? null;     // a reload counts it as read, though the 20 requests listed may not name it
    state.written_back = Object.assign({}, p.backHash, p.wroteBack);
    state.human_base = diff ? p.humanBase : null;
    const targetName = (p.workspace && p.workspace.target) || (p.doc && String(p.doc).replace(/\.json$/, "")) || null;
    const { compare_against: compareAgainst, expected } = launchCompare(targetName);
    if (p.workspace) {
      const plan = window.LaunchPanel?.plan?.();
      state.workspace = p.workspace;
      const watched = FW()?.state?.().entries || [];
      state.ready = watched.some(e => e.name === "go" && e.trigger && e.perm === "granted") &&
        p.workspace.files.every(path => watched.some(
          e => e.name === path && e.tab && e.perm === "granted" && !e.missing));
      state.built = !window.AppLive?.artifact?.()?.data?.unbuilt;
      state.launch = { configured: !workspacePlanError(plan), function: window.AppLive?.func?.() || p.workspace.function,
        compare_against: compareAgainst, expected };
    } else {
      state.launch = Object.assign({}, state.launch || {}, { compare_against: compareAgainst, expected });
    }
    return state;
  }

  async function writeJson(dir, parts, obj) {
    let d = dir;
    for (const part of parts.slice(0, -1)) d = await d.getDirectoryHandle(part, { create: true });
    const fh = await d.getFileHandle(parts[parts.length - 1], { create: true });
    const w = await fh.createWritable();
    await w.write(JSON.stringify(obj, null, 2) + "\n");
    await w.close();
  }
  async function listNames(dir) {
    const out = [];
    if (!dir) return out;
    try {
      if (typeof dir.keys === "function") { for await (const k of dir.keys()) out.push(k); }
      else if (typeof dir.entries === "function") { for await (const [k] of dir.entries()) out.push(k); }
    } catch (e) { /* unreadable: nothing to trim */ }
    return out;
  }
  async function histDir(p, create) {
    try { return await p.dir.getDirectoryHandle(HIST, { create: !!create }); } catch (e) { return null; }
  }
  // The ring keeps its newest pair.history files; the agent's own files in it are never touched.
  async function trim(p) {
    const d = await histDir(p, false);
    if (!d) return;
    for (const name of ringTrim(await listNames(d), setting("pair.history"), p.written)) {
      try { await d.removeEntry(name); } catch (e) { /* gone already, or not ours to remove */ }
    }
  }
  // One writer: queued history files first (the state names the newest), then the extra file and the state, again while
  // anything changed. The extra goes first, so a new state never sits beside an older extra.
  // A call during a write joins it: the promise is the whole loop's. A heartbeat (`beat`) rewrites only the last
  // state's alive_at, so its base and seq stay the newest publication's and the agent's base never ages out.
  function flush(p, beat) {
    if (p.refused) return Promise.resolve();      // its folder's state is not this page's to write over (attach)
    if (!beat) p.whole = true;
    if (p.writing) { p.again = true; return p.flushing; }
    p.writing = true;
    p.flushing = (async () => {
      try {
        do {
          p.again = false;
          if (P !== p && !p.closing) return;
          const whole = p.whole || !p.lastState;
          p.whole = false;
          try {
            if (!whole) {
              p.lastState = Object.assign({}, p.lastState, { alive_at: new Date().toISOString() });
              await writeJson(p.dir, [STATE], p.lastState);
              p.error = null; p.writtenAt = Date.now();
              continue;
            }
            p.publishing = true;          // (a heartbeat above writes no source: only this is "writing", see FW tick)
            let wrote = 0;
            // one at a time, and off the queue only once written: a refused write (permission) is tried again
            while (p.histQueue.length) {
              await writeJson(p.dir, [HIST, p.histQueue[0].name], p.histQueue[0].doc);
              p.histQueue.shift();
              wrote++;
            }
            if (wrote) await trim(p);
            // The extra file goes first and names the code on screen, the write-back then writes only what it names, so
            // the folder never holds typing the extra file does not name, and the state follows, naming what the
            // write-back left unsynced.
            if (P === p) refresh(p);
            const doc = docOf(p, null), n = p.n, an = p.lastAgentN ?? 0, files = pairFiles(doc), src = doc.sources || {};
            await writeJson(p.dir, [EXTRA], files.extra);
            p.published = Object.assign({}, src);
            const disk = P === p ? await FW()?.syncSources?.() : null;
            for (const [f, t] of Object.entries(src)) if (disk?.[f] === t) p.synced[f] = t;
            files.state.not_on_disk = Object.keys(src).filter(f => !disk || disk[f] !== src[f]);
            await writeJson(p.dir, [STATE], files.state);
            p.lastState = files.state;
            remember(p, doc, n, an);
            p.error = null; p.writtenAt = Date.now();
          } catch (e) {
            p.whole = p.whole || whole;
            p.error = String((e && e.message) || e);
            if (e && e.name === "NotAllowedError" && FW() && FW().pairDenied) FW().pairDenied(p.dir);
          } finally { p.publishing = false; }
          if (FW() && FW().paint) FW().paint();
        } while (p.again);
      } finally { p.writing = false; }
    })();
    return p.flushing;
  }
  function publish(p) {
    if (!p || p.pubTimer) return;
    p.pubTimer = setTimeout(() => { p.pubTimer = 0; flush(p); reportSettings(p); }, 60);
  }
  // An MCP agent reads the same table through the serve (its page_settings tool), where the serve offers MCP: the
  // page reports it on each change and again every REPORT_MS while the folder is attached, hidden tabs too, and the
  // serve keeps it in memory for half an hour (serve/page_settings.py), so the agent reads it however long the person
  // only watches. A changed table goes as a plain write, the person's action, and so does the table's first report
  // after the front's resting answer once the person uses the tab again, which brings their serve back. A plain report
  // that fails goes again 2, 4, 8, 16 and 32 s after each failure, or after the answer's Retry-After when that is
  // longer (a release's drain asks for 30 s), and after that with the keep-alive, so no write repeats for good. A
  // report with no answer in REPORT_WAIT_MS is given up, so it never blocks the reports after it.
  // The page's own reports go marked as its poll (POLL_HEADER): the keep-alive of an unchanged table, and the table
  // again once the page sees that its serve came back without it (KAgentActivity.backs: a serve's activity answer
  // after the front's resting one, or after a restart). On a people front a marked report moves no clock and never
  // starts a stopped serve: the front answers it then itself (resting) and keeps nothing (serve/people.py POLL_WRITE,
  // CLOCKLESS). A hidden tab polls no activity, so after a serve comes back that the page did not see go (an
  // agent's call after the idle stop, a release's restart), the agent reads no table until the next keep-alive, at
  // most REPORT_MS later.
  const REPORT_MS = 5 * 60 * 1000;
  const REPORT_MIN_MS = 2000;
  const REPORT_RETRIES = 5;
  const REPORT_WAIT_MS = 30000;
  let usedAt = 0;
  function reportSettings(p) {
    const st = window.UICaps && UICaps.status ? UICaps.status() : null;
    if (P !== p || p.noReport || p.reporting || !st || st.mcp !== true || !window.KSettings ||
        !KSettings.agentTable || !window.Panes || !Panes.httpPost) return;
    // Bounds and options can change without a value changing, so compare the table the agent will read.
    // Reports stay at most every REPORT_MIN_MS; the 500 ms tick sends the newest table after a burst of changes.
    const rows = KSettings.agentTable(), sig = JSON.stringify(rows), now = Date.now(), since = now - p.reportedAt;
    if (sig !== p.sent) { p.sent = sig; p.fails = 0; p.retryAt = 0; p.resting = false; }   // a new table: tried afresh
    const backs = window.KAgentActivity && KAgentActivity.backs ? KAgentActivity.backs() : 0;
    if (backs !== p.backs) { p.backs = backs; p.lost = true; }               // a serve that came back holds no table
    const plain = sig !== p.reported && since >= REPORT_MIN_MS && p.fails <= REPORT_RETRIES && now >= p.retryAt &&
                  (!p.resting || usedAt > p.reportedAt);
    if (!plain && since < REPORT_MS && !(p.lost && since >= REPORT_MIN_MS)) return;
    p.reportedAt = now; p.reporting = true; p.lost = false;
    const extra = typeof AbortSignal !== "undefined" && AbortSignal.timeout
      ? { signal: AbortSignal.timeout(REPORT_WAIT_MS) } : {};
    if (!plain) extra.headers = { "Content-Type": "application/json", "X-KScope-Poll": "1" };
    const failed = (r) => {
      if (!plain) return;                                 // the keep-alive goes again by itself
      p.fails++;
      const asked = (r && r.res && r.res.headers ? Number(r.res.headers.get("Retry-After")) : 0) * 1000 || 0;
      p.retryAt = Date.now() + Math.max(REPORT_MIN_MS * 2 ** (p.fails - 1), asked);
    };
    Promise.resolve(Panes.httpPost("api/page_settings", { name: p.doc, settings: rows }, extra))
      .then((r) => {
        const j = (r && r.json) || {};
        if (j.code === "public_serve") p.noReport = true;                          // keeps none
        else if (r && r.ok && j.resting) { p.resting = true; p.reported = null; p.fails = 0; }  // kept nowhere
        else if (r && r.ok) { p.reported = sig; p.fails = 0; p.resting = false; }
        else failed(r);
      }, () => failed(null))
      .finally(() => { p.reporting = false; });
  }
  // A new result (a build or any kind): its own file in the ring, holding the picture with it.
  function snapshot(p, info) {
    let name = historyName({ at: Date.now(), version: info.version, actor: info.actor, reqId: info.reqId,
                             kind: info.kind, digest: info.digest });
    // two results with one name (one second, one kind) keep both files
    if (p.names.has(name)) name = name.replace(/\.json$/, "-" + (p.seq + 1) + ".json");
    p.names.add(name);
    p.written.push(name);
    if (p.names.size > 2000) p.names = new Set(Array.from(p.names).slice(-1000));
    if (p.written.length > 2000) p.written = p.written.slice(-1000);
    p.previous = ringKeep(setting("pair.history")) > 1 ? p.history : null;
    p.history = HIST + "/" + name;
    const doc = docOf(p, undefined, info.reqId);
    remember(p, doc, p.n);
    // The live reply owns current text and what restore reads back; result history needs no additional copies.
    delete doc.sources; delete doc.version_ids; delete doc.human_base;
    p.histQueue.push({ name, doc });
    if (p.pubTimer) { clearTimeout(p.pubTimer); p.pubTimer = 0; }
    flush(p);
  }

  // ------------------------------------------------------------------ whole results (go "get")
  // Each kind's read op, as the KernelScope MCP fetched it (docs/PAIR_LOOP.md "For agents"); the trace read takes the
  // MCP binding's rows (serve/mcp_binding.py MCP_DEFAULTS), which `args` may page on. The page's own keys win.
  const runRead = (id) => ["runs", { run_id: id }];
  const FETCH = {
    time: runRead,
    // a time against an earlier version is a stored pair (benchpair.js openStored reads it so)
    pair: (id) => ["bench_ledger", { pair: id }],
    check: runRead,
    ktime: (id) => ["ktime_get", { run_id: id }],
    ncu: (id) => ["profile_get", { run_id: id }],
    sass_trace: (id) => ["sass_trace_get", { run_id: id, limit: 64, format: "rows", document: false }],
    cuda_trace: (id) => ["trace_get", { id }],
  };
  // `results`: the kernel's stored results of every version, newest first, `limit` of each kind (20): the serve's runs
  // {name, kinds, rows_limit} and, for CUDA traces, trace_list. Each row keeps the serve's fields but `read` (a call the
  // agent cannot make) and gains `get`, the fetch whose op is that read (`time` for runs {run_id}, which answers any
  // run's row whole), and `entry`, how the person's page words it (resultentry.js: their local time, the version's
  // short name, a recording's own label). `args` take `function` and `limit` only, so the kernel is always the page's.
  const EARLIER = ["sassrun", "pair", "ktime", "sasstrace", "profile"];
  const KIND_OF_READ = Object.fromEntries(["time", "ktime", "ncu", "sass_trace", "cuda_trace"]
    .map((k) => [FETCH[k]("")[0], k]));
  async function earlierResults(p, g) {
    const a = g.args || {}, limit = a.limit == null ? 20 : a.limit;
    const filter = Object.assign({ name: p.doc }, a.function == null ? {} : { function: a.function });
    const ask = async (op, body) => {
      const t = await Panes.httpPost("api/" + op, Object.assign(body, filter, { format: "json" }), AGENT_MARK());
      return !t.sent ? null : t.parsed ? t.json : { ok: false, stage: "malformed", error: "malformed reply (" + t.status + ")" };
    };
    const runs = await ask("runs", { kinds: EARLIER, rows_limit: limit });
    const traces = runs && runs.ok !== false ? await ask("trace_list", { limit }) : null;
    if (!runs || (runs.ok !== false && !traces)) return { why: "the server did not answer" };
    if (runs.ok === false || traces.ok === false) return { reply: runs.ok === false ? runs : traces };
    const listed = (rows) => (rows || []).map((r) => {
      const { read, ...row } = r;
      const when = r.seeded && window.OutputPane && OutputPane.runOptionWhen ? OutputPane.runOptionWhen(r, rows) : undefined;
      const entry = window.ResultEntry
        ? ResultEntry.text(r, { vid: r.seeded ? null : r.measured_version_id || r.version_id, when }) : null;
      return Object.assign(row, { get: { kind: KIND_OF_READ[read.op], id: read.run_id || read.id }, entry });
    });
    const results = Object.fromEntries(EARLIER.map((k) => [k, listed(runs.rows[k])]));
    results.trace = listed(traces.rows);
    return { reply: { ok: true, schema: "kscope-results@1", filters: runs.filters, results } };
  }
  async function writeText(dir, path, text) {
    let d = dir;
    const parts = path.split("/");
    for (const part of parts.slice(0, -1)) d = await d.getDirectoryHandle(part, { create: true });
    const w = await (await d.getFileHandle(parts[parts.length - 1], { create: true })).createWritable();
    await w.write(text);
    await w.close();
  }
  // A reply into kscope-results/<request>.<key>.json (pages first, so the outline never names a file not there yet).
  async function writeResult(p, a, key, reply) {
    const base = RES + "/" + resultBase(a.id) + "." + key;
    const r = pageResult(reply, base);
    if (r.error) throw new Error(r.error);
    const left = () => { if (P !== p || a.cancelled) throw new Error("the page left the kernel before it was written"); };
    for (const pg of r.pages) { left(); await writeText(p.dir, pg.name, JSON.stringify(pg.doc) + "\n"); }
    left();
    await writeText(p.dir, base + ".json", JSON.stringify(r.doc) + "\n");
    // the request owns these files only once every one is written, so the ring never deletes a file it did not write
    a.R.pages = a.R.pages || {};
    a.R.pages[key] = r.pages.length;
    return base + ".json";
  }
  // A stored result with its comparison in `comparison`, so an agent never takes its absence for "nothing to compare": a
  // check's from the stored run's table (serve/run/records.py table_of), each output's row as checkRows reads a live reply,
  // and a block trace's as trace_get answers it. A plain trace has none to lose.
  function withComparison(kind, reply) {
    if (kind === "check") {
      const rows = checkRows(reply.table);
      return Object.assign({}, reply, { comparison: rows }, rows ? {} : { comparison_why: reply.table
        ? "nothing was compared: no reference or original ran beside this check, and no output of the plan's " +
          "[expected] judged it. A check compares only while the person has the kernel's \"compare with the " +
          "reference\" switch on in the Execution pane"
        : "this run's stored record holds no outputs: it read no buffer back, or it is older than records that keep " +
          "them. Ask for check in want again to see its comparison" });
    }
    if (kind === "cuda_trace" && reply.summary && reply.summary.block_trace && !reply.comparison)
      return Object.assign({}, reply, { comparison: null, comparison_why: "this stored trace holds no comparison: only a " +
        "block trace's SASS side keeps it, in a record that is new enough. Read the SASS side, or ask for cuda_trace in " +
        "want again" });
    return reply;
  }
  async function fetchOne(p, a, g) {
    let reply, fetchedId = null;
    if (g.kind === "plan") {
      const lp = window.LaunchPanel;
      if (!lp || !lp.planForAgent) return { why: "this page has no launch plan pane" };
      reply = await lp.planForAgent(null);
    } else if (g.kind === "plan_keys") {
      // every launch plan key with its values, default, example and the plan check's answer to a wrong value
      let r = null;
      try { r = await fetch("api/plan_keys?format=json", { cache: "no-store" }); } catch (_) { r = null; }
      if (!r) return { why: "the server did not answer" };
      try { reply = await r.json(); } catch (_) { reply = { ok: false, stage: "malformed", error: "malformed reply (" + r.status + ")" }; }
    } else if (g.kind === "isa" || g.kind === "sass_atlas") {
      const args = g.args && typeof g.args === "object" ? g.args : {};
      const parts = [];
      for (const [k, v] of Object.entries(args)) {
        if (v == null || k === "format") continue;
        parts.push(encodeURIComponent(k) + "=" + encodeURIComponent(Array.isArray(v) ? v.join(",") : String(v)));
      }
      if (g.kind === "sass_atlas") parts.push("format=json");
      const url = (g.kind === "isa" ? "api/isa_skim" : "api/sass_atlas.md") + (parts.length ? "?" + parts.join("&") : "");
      let r = null;
      try { r = await fetch(url, { cache: "no-store" }); } catch (_) { r = null; }
      if (!r) return { why: "the server did not answer" };
      try { reply = await r.json(); } catch (_) { reply = { ok: false, stage: "malformed", error: "malformed reply (" + r.status + ")" }; }
    } else if (g.kind === "sass_diagnose" || g.kind === "sass_banks" || g.kind === "sass_check") {
      const args = g.args && typeof g.args === "object" ? g.args : {};
      const A = window.AppLive;
      let body, builtV = null;
      if (g.kind === "sass_check") {
        const arch = (args.arch != null && args.arch !== "") ? args.arch : (A && A.arch ? A.arch() || null : null);
        body = Object.assign({ format: "json" }, args);
        if (arch && (body.arch == null || body.arch === "")) body.arch = arch;   // "" is no arch, as above
      } else {
        // they read the kernel's stored build, so like `sass` they answer only for the code now, built
        if (A && A.look && A.look()) return { why: "the page shows a saved state (a look), not the code now" };
        refresh(p);
        if (p.builtVersion !== p.lastV)
          return { why: "the code now is not built, so this would read an older build: ask for build in want first" };
        // an inline SASS build whose patch has not landed stores its marker build, which is not the code (as for time)
        if (patchPending())
          return { why: "the build on screen is an inline SASS build whose patch has not landed (or was refused), so " +
            "this would read its marker build: ask again once latest.build says the patch landed" };
        builtV = p.builtVersion;
        const fn = (args.function != null && args.function !== "") ? args.function : (A && A.func ? A.func() || null : null);
        if (!fn) return { why: "no function is on screen: ask for build in want first, or pass function in args" };
        const patchId = args.patch_id != null ? args.patch_id : (A && A.activePatch ? A.activePatch() || 0 : 0);
        const defaults = g.kind === "sass_banks" ? { format: "json", suggest: true } : { format: "json" };
        body = Object.assign(defaults, args, { name: p.doc, function: fn });
        if (patchId && body.patch_id == null) body.patch_id = patchId;
      }
      const t = await Panes.httpPost("api/" + g.kind, body, AGENT_MARK());
      if (!t || !t.sent) return { why: "the server did not answer" };
      reply = t.parsed ? t.json : { ok: false, stage: "malformed", error: "malformed reply (" + t.status + ")" };
      if (g.kind !== "sass_check") {
        // the reply is of the build the request went out against, unless the page built again while it ran
        refresh(p);
        if (p.builtVersion !== builtV)
          return { why: "the page built the code again while this ran, so the reply may be of either build: ask again" };
        // the version a diagnosis is of, so a hint is never applied to code it was not made from (typing during the
        // wait changes the code now, not the build it read)
        const own = reply && typeof reply === "object" && !Array.isArray(reply);
        if (own && reply.version == null) reply.version = builtV;
      }
    } else if (g.kind === "selection") {
      if (!window.SassPick) return { why: "this page has no SASS pane" };
      reply = { ok: true, schema: "kscope-selection@1", selection: selectionOf(Infinity) };
    } else if (g.kind === "settings") {
      if (!window.KSettings || !KSettings.agentTable) return { why: "this page has no settings" };
      reply = { ok: true, schema: "kscope-settings@1", settings: KSettings.agentTable() };
    } else if (g.kind === "sass") {
      reply = sassNow(p, g.args);
      if (reply.why) return { why: reply.why };
    } else if (g.kind === "results") {
      const got = await earlierResults(p, g);
      if (got.why) return { why: got.why };
      reply = got.reply;
    } else {
      const e = p.latest[g.kind];
      const id = g.id || (e && e.version === p.lastV ? e.id : null);
      fetchedId = id;
      if (!id) return { why: g.id ? "no id" : e && e.version === p.lastV && e.ok !== false
        ? "the serve did not store this " + g.kind + " result, so there is nothing to fetch: ask for it again"
        : "no " + g.kind + " result for this code: ask for it in want first" };
      const [op, own] = FETCH[g.kind](id);
      const body = Object.assign({}, own, g.args || {}, { name: p.doc }, g.kind === "cuda_trace" ? { id } : { run_id: id });
      // a failed run's record is read by its id alone (serve/ktime_docs.py)
      if (g.kind === "ktime" && /^rf_/.test(id)) delete body.name;
      // A time that rode the build is stored when the build's verify lands, usually within seconds
      // (serve/phase_a_runs.py): until then its read answers phase_a_run_verifying, so it is asked again, a minute at most.
      for (let tries = 0; ; tries++) {
        const t = await Panes.httpPost("api/" + op, body, AGENT_MARK());
        if (!t.sent) return { why: "the server did not answer" };
        reply = t.parsed ? t.json : { ok: false, stage: "malformed", error: "malformed reply (" + t.status + ")" };
        if (!(reply && reply.code === "phase_a_run_verifying") || tries >= 40 || P !== p || a.cancelled) break;
        await sleep(1500);
      }
      // a time against an earlier version is a stored pair (its run says so, whichever time it was), read whole as
      // the ledger keeps it
      if (g.kind === "time" && reply && reply.ok !== false && reply.run && reply.run.kind === "pair" &&
          P === p && !a.cancelled) {
        const [lop, lown] = FETCH.pair(id);
        const t = await Panes.httpPost("api/" + lop, Object.assign({}, lown, { name: p.doc, pair: id }), AGENT_MARK());
        if (!t.sent) return { why: "the server did not answer" };
        reply = t.parsed ? t.json : { ok: false, stage: "malformed", error: "malformed reply (" + t.status + ")" };
      }
    }
    if (P !== p || a.cancelled) return { why: "the page left the kernel before it was written" };
    if (fetchedId && reply && reply.ok !== false) reply = withComparison(g.kind, reply);
    const file = await writeResult(p, a, g.key, reply);
    // a refusal is written too, so its whole answer is there to read, but it is no result
    if (!reply || reply.ok === false)
      return { why: String((reply && reply.error) || "the server refused it") + " (its answer: " + file + ")" };
    // the newest whole copy of the current code's result is named beside its summary, when it is that very result
    const e = p.latest[g.kind];
    if (fetchedId && !g.id && e && e.id === fetchedId && e.version === p.lastV) e.file = file;
    return { file };
  }
  async function fetchAll(p, a) {
    const R = a.R;
    R.files = R.files || {};
    for (const g of a.get) {
      if (P !== p || a.cancelled) break;
      let out;
      try { out = await fetchOne(p, a, g); } catch (e) { out = { why: String((e && e.message) || e) }; }
      if (out.why) { R.unfetched = R.unfetched || {}; R.unfetched[g.key] = out.why; }
      else R.files[g.key] = out.file;
      if (P === p) publish(p);
    }
  }
  // The files of the requests the state no longer keeps (addReq), deleted by the pair that dropped them.
  async function sweep(p) {
    if (!p.dropped.length) return;
    let d = null;
    try { d = await p.dir.getDirectoryHandle(RES); } catch (e) { p.dropped = []; return; }
    while (P === p && p.dropped.length) {
      const n = p.dropped.shift();
      try { await d.removeEntry(n); } catch (e) { /* gone already */ }
    }
  }

  // ------------------------------------------------------------------ results
  // The source file a ktime producer line is in: the serve's own word for it (`file`), else the SASS row at its address
  // (multi-file kernels), else the main file.
  function fileOfLine(line, pc, file) {
    if (typeof file === "string" && file) return fileName(basename(file));
    try {
      const insns = typeof sassInsns !== "undefined" && Array.isArray(sassInsns) ? sassInsns : [];
      const want = pc ? parseInt(pc, 16) : NaN;
      const ins = insns.find(x => x && (x.addr >>> 0) === want);
      if (ins && typeof ins.file === "string" && ins.file) return fileName(basename(ins.file));
    } catch (e) { /* no SASS on screen */ }
    const p = P;
    const names = p && p.files ? Object.keys(p.files) : [];
    return names.length ? names[0] : null;
  }
  const agentNow = (p) => !!(p && p.active && p.active.live);
  // A kind of the agent's request landed as latest's entry `e`: done, and kept in the request apart from latest, which
  // holds results for the code now. A build shows in latest.build, so it is not in done.
  function land(R, k, e) {
    if (k !== "build") {
      R.pending = R.pending.filter(x => x !== k);
      if (R.done.indexOf(k) < 0) R.done.push(k);
    }
    R.results = Object.assign(R.results || {}, { [k]: Object.assign({}, e) });
  }
  // The request of this folder whose result is run `rid`, or null.
  const requestOfRun = (p, rid) => p.order.find(id => Object.values((p.requests[id] || {}).results || {})
    .some(e => e && e.id === rid)) || null;
  // The agent's request a result answers, else null (the person's). A step's chain names the step's id (step), so only
  // that id is the agent's, whatever else lands meanwhile. The time riding the agent's build (build) comes with no id,
  // so while that build is out a result of the kind riding it that names no id is its.
  function answers(p, d) {
    const a = p.active;
    if (!a || a.R.pending.indexOf(d.kind) < 0) return null;
    if (d.req != null) return d.req === a.req ? a : null;
    return a.buildBefore != null && a.current === d.kind ? a : null;
  }
  // The saved state a result measured, as its reply names it (serve/run/records.py MEASURED_KEYS), for latest.
  const measured = (r) => (r && typeof r.measured_version_id === "string" && r.measured_version_id
    ? { measured_version_id: r.measured_version_id } : {});
  // A timeline that also timed (ktime {time: true}, serve/ktime_timed.py) answers time from its base_run: stored as a
  // timed run (runs {run_id}), so the Timing tab reads it from the ledger. One that did not ride leaves time pending.
  function onTimedBase(p, d, aKtime, version) {
    const b = d.payload && d.payload.base_run;
    if (!b || typeof b !== "object" || (b.ok !== true && b.stage === "dispatch")) return;
    const a = aKtime && aKtime.R.pending.indexOf("time") >= 0 ? aKtime : null;
    // the base run launched as the timeline did, so the timeline's default-launch warning is the time's too
    const base = { ok: b.ok === true, benchmark: b.benchmark, error: b.error, stage: b.stage,
                   timing_withheld: b.timing_withheld, launch_key: b.launch_key, subject: b.subject, gpu: b.gpu,
                   function: d.payload.function, execution: d.payload.execution, run: d.payload.run,
                   default_launch: d.payload.default_launch, timing: b.timing };
    const dg = digest("time", base, { baselines: p.baselines, fileOfLine, requestOf: (rid) => requestOfRun(p, rid) });
    p.baselines = baselinesAfter(p.baselines, dg, base);
    p.latest.time = Object.assign({ version, id: typeof b.run_id === "string" && b.run_id ? b.run_id : null }, dg,
                                  measured(d.payload), measured(b), { by: a ? "agent" : "human", via: "ktime" });
    if (a) {
      land(a.R, "time", p.latest.time);
      if (!dg.ok && a.last) a.last.ok = false;    // the step's time failed: cheap stops here as for the timeline's
    }
    if (aKtime && !a && !dg.ok && aKtime.last) aKtime.last.ok = false;
    snapshot(p, { kind: "time", digest: dg, actor: a ? "agent" : "human", reqId: a ? a.id : null, version });
    try {
      if (dg.ok && window.OutputPane && OutputPane.forgetRead && window.SassEdit && SassEdit.loadStoredTiming) {
        OutputPane.forgetRead("timing");
        SassEdit.loadStoredTiming();
      }
    } catch (e) { /* the Timing tab keeps what it shows */ }
  }
  // The code on screen now, for a result that lands while the pair attaches (attach): `clean` when it is the code of
  // the last build.
  function codeAt() {
    const files = codeNow(), le = LE();
    return files ? { version: codeVersion(files), clean: !!(le && le.isDirty && le.isDirty() === false) } : null;
  }
  function sameCode(at) { const now = codeAt(); return !!(now && now.version === at.version); }
  function onResult(d, at) {
    const p = P;
    // a look measures another version; another kernel's result is not this one's (held: as it was when it landed)
    if (at === undefined && window.AppLive && AppLive.look && AppLive.look()) return;
    if (!p && pairing) { const c = codeAt(); pairing.held.push(() => onResult(d, c)); return; }
    // the page announces a plain Run as "run" (sassedit.js announceResult), which is the check
    if (d && d.kind === "run") d = Object.assign({}, d, { kind: "check" });
    if (!p || p.refused || !d || KINDS.indexOf(d.kind) < 0) return;
    // one that landed while the pair attached is of the code then: kept only when that was built and is still on
    // screen, so the state and its history file show it as the current code's
    if (at !== undefined && !(at && at.clean && sameCode(at))) return;
    refresh(p);
    // the agent's only when it answers the agent's request (a person's step of that kind can land meanwhile)
    const a = answers(p, d);
    // While the agent's request is out, a person's result that measured another saved state than the one on screen (a
    // slow run of older code) is of no code the pair names now: it is dropped, so it never takes the agent's place in
    // latest, which the request's get then reads.
    const vid = d.payload && typeof d.payload.measured_version_id === "string" ? d.payload.measured_version_id : null;
    if (!a && agentNow(p) && vid && shownState() && vid !== shownState()) return;
    // the agent's result is of the code its build took; another is of the last clean build
    const version = at ? at.version : (agentNow(p) && p.active.buildVersion) || p.builtVersion || p.lastV;
    const dg = digest(d.kind, d.payload, { baselines: p.baselines, fileOfLine, fn: d.fn,
                                           requestOf: (rid) => requestOfRun(p, rid) });
    if (d.kind === "time") p.baselines = baselinesAfter(p.baselines, dg, d.payload);
    const id = idOf(d.kind, d.payload, d.fn);
    p.latest[d.kind] = Object.assign({ version, id }, dg, measured(d.payload), { by: a ? "agent" : "human" });
    if (a) {
      land(a.R, d.kind, p.latest[d.kind]);
      a.last = { kind: d.kind, ok: dg.ok };
    }
    snapshot(p, { kind: d.kind, digest: dg, actor: a ? "agent" : "human", reqId: a ? a.id : null, version });
    if (d.kind === "ktime") onTimedBase(p, d, a, version);
  }
  function onLoop(d, at) {
    const p = P;
    if (!p && pairing) { const c = codeAt(); pairing.held.push(() => onLoop(d, c)); return; }
    if (!p || p.refused || !d) return;
    if (d.kernel && d.kernel !== p.doc) return;
    if (at !== undefined && !(at && sameCode(at))) return;      // (as a held result)
    if (d.build) {
      refresh(p);
      const dg = digest("build", d.build);
      const a = agentNow(p) ? p.active : null;
      // the runner's own build (its dispatch number, not the first to end) knows the code it took; another build is
      // the code on screen
      const mine = a && a.buildBefore != null && d.seq != null && d.seq === a.buildBefore + 1;
      // go's add built the code it was sent, but holds only the files its build read (refresh has the files the page
      // shows now): its results are of those, so a file it did not read never reads as a newer edit
      if (mine && a.addCode) {
        const read = Object.keys(p.files || {}).filter(f => has(a.addCode, f));
        a.buildVersion = codeVersion(Object.fromEntries(read.map(f => [f, a.addCode[f]])));
        a.addCode = null;
      }
      // (one that landed while the pair attached: the code then, which that build took when it passed)
      const version = mine ? a.buildVersion : at ? at.version : dg.ok ? (p.builtVersion || p.lastV) : p.lastV;
      if (mine) { a.buildBefore = null; if (dg.ok) p.builtVersion = a.buildVersion; }
      // a build a newer edit superseded is no result: the newer build's is. One that passed while the pair attached
      // took code the page names only if the editor still held it when the build landed.
      const used = d.build.stale !== true && !(at !== undefined && dg.ok && !(at && at.clean));
      if (used) {
        // the agent's only when it is the runner's own build: a person's build that ends meanwhile is the person's
        const by = mine ? a : null;
        p.latest.build = Object.assign({ version }, dg, { by: by ? "agent" : "human" });
        if (by) land(by.R, "build", p.latest.build);
        snapshot(p, { kind: "build", digest: dg, actor: by ? "agent" : "human", reqId: by ? by.id : null, version });
      }
      // the newest build sent, and whether the serve's cubin is now the code it names (run). A stale one changed the
      // cubin too (a memo hit installs it), so it says nothing is known.
      if (d.seq != null && !(p.lastBuild && p.lastBuild.seq > d.seq))
        p.lastBuild = { seq: d.seq, version, ok: used && dg.ok === true };
    }
    for (const w of p.waiters.slice()) {
      if (!w.pred(d)) continue;
      p.waiters = p.waiters.filter(x => x !== w);
      w.resolve(d);
      break;                       // one record answers one waiter
    }
  }
  function nextLoop(p, pred) {
    let res, val = null, done = false;
    const promise = new Promise((r) => { res = r; });
    const w = { pred, resolve: (d) => { if (done) return; done = true; val = d; res(d); } };
    p.waiters.push(w);
    return { promise, peek: () => val,
             cancel: () => { p.waiters = p.waiters.filter(x => x !== w); w.resolve(null); } };
  }

  // ------------------------------------------------------------------ requests
  function addReq(p, id, R) {
    p.requests[id] = R;
    p.seen.add(id);
    if (p.seen.size > 2000) p.seen = new Set(Array.from(p.seen).slice(-1000));
    p.order = p.order.filter(x => x !== id).concat(id);
    // the newest 20; a running or queued one is never dropped
    while (p.order.length > 20) {
      const old = p.order.find(x => DONE.indexOf((p.requests[x] || {}).state) >= 0);
      if (!old) break;
      p.order = p.order.filter(x => x !== old);
      // its result files go with it (sweep), and no summary names them any more
      const gone = resultFiles(old, p.requests[old].pages);
      if (gone.length) {
        p.dropped = p.dropped.concat(gone);
        for (const k of LATEST) {
          const e = p.latest[k];
          if (e && e.file && gone.indexOf(e.file.slice(RES.length + 1)) >= 0) delete e.file;
        }
      }
      delete p.requests[old];
    }
  }
  // What has not started is cancelled; the kind on the GPU now finishes and lands (done, or refused if it was skipped).
  function cancelReq(p, id) {
    const R = has(p.requests, id) ? p.requests[id] : null;
    if (!R || DONE.indexOf(R.state) >= 0) return;
    const a = p.active && p.active.id === id ? p.active : null;
    // on the GPU now: the current kind, and time when it rides the timeline's dispatch
    const out = a && a.current ? [a.current].concat(a.current === "ktime" && a.ride ? ["time"] : []) : [];
    R.cancelled = R.cancelled.concat(R.pending.filter(k => out.indexOf(k) < 0));
    R.pending = R.pending.filter(k => out.indexOf(k) >= 0);
    R.state = "cancelled";
    p.queue = p.queue.filter(q => q.id !== id);
    if (p.active && p.active.id === id) p.active.cancelled = true;
  }
  // The watch calls this before landing anything. A refusal consumes the id and runs no part of it.
  // `of`: "human" when the person edited after the base the request sent, "base" when the page does not know that base.
  // Either way the files now hold the page's text (filewatch.js checkRequest writes it back), so the agent's change to
  // them since then is gone.
  // A request that brought no change of the agent's files (only get, want, plan or set) lost nothing, so its words say
  // that rather than telling the agent to redo a change it never made.
  function retryWhy(p, base = p.base, of = "human", lost = true) {
    const cause = of === "hash" ? 'The base you sent is a bare "version", which names no publication: a base is the state\'s "base" ("<version>:<seq>")'
      : of === "base" ? "The base you sent is unknown or expired (a base lasts up to an hour after its publication, or for as long as the code is still its code and you have not changed it since)"
      : "The person changed the code after the version you based this on";
    if (!lost) return cause + ", so nothing was applied or run. Your files were not changed. Read human_diff, then " +
      "send the request again with a new id and base: " + base + ".";
    return cause + ", so nothing was applied or run, and the files now hold the " + (of === "human" ? "person's" : "page's") +
      " text: a change you made to them since then is gone. Read human_diff and the files (for a file that not_on_disk " +
      "names, its text in kscope-extra.json's sources), redo your change on the current code, and send it with a new " +
      "id and base: " + base + ".";
  }
  function admit(text, unsynced, lands) {
    const g = parseGo(text), p = P, r = g.req;
    if (!p) return true;
    if (r) { p.goError = null; if (r.id != null) p.goRead = r.id; publish(p); }
    if (p.refused) return "repeat";
    if (r?.id != null && p.seen.has(r.id)) {
      // the same go read again changes nothing, but an id older than the newest 20 requests, which the state no longer
      // lists, gets an answer: else nothing tells the agent its request will never run
      if (!has(p.requests, r.id)) {
        p.goError = { why: "the id " + r.id + " was used by a request older than the newest 20, and an id runs once: " +
                           "send it again with a new id", id: r.id };
      }
      return "repeat";
    }
    if (!r) { request(text); return "repeat"; }
    if (!lands && !r.want.length && !r.get.length && !r.plan && !r.set && !r.add) { p.notice = null; return true; }
    refresh(p);
    const known = !r.base || setSince(p, r.base);
    const diff = unifiedDiff(p.humanBase, p.files, { cap: Infinity });
    if (!known || diff || unsynced?.length) {
      const of = known ? "human" : VERSION_RE.test(r.base) ? "hash" : "base", lost = !!lands, why = retryWhy(p, p.base, of, lost);
      if (r.id != null) addReq(p, r.id, { state: "refused", mode: modeNow(), done: [], pending: [], refused: {}, cancelled: [], why, retry: of, lost });
      else p.goError = { why, id: null };
      p.notice = (lost ? "Sent the agent's change back" : "Refused the agent's request") +
        (known ? ": it was made before your latest edit" : of === "hash" ? ": its base was the code's version, not the state's base"
          : ": it was based on code this page no longer knows");
      publish(p);
      return "refused";
    }
    if (!r.base) { p.humanBase = p.files; p.baseWarning = null; }
    p.notice = null;
    p.personHeld = null;              // the agent works from a picture it read after the reload now
    return true;
  }
  // A go file's text: true when it was a request (answered in the state), "off" when agent requests are off or there is
  // no agent folder (the watch then lands the files under the page's own rule), false for the older text trigger.
  function request(text, admitted) {
    const g = parseGo(text);
    if (g.legacy) return false;
    const p = P;
    if (!p) return "off";
    if (p.refused) return true;      // a folder whose state could not be read back is answered by nothing (attach)
    p.goError = null;
    // (requests is a prototype-free map: an id like "constructor" is an id)
    if (g.error) {
      if (g.id != null && !p.seen.has(g.id))
        addReq(p, g.id, { state: "refused", mode: modeNow(), done: [], pending: [], refused: {}, cancelled: [],
                          why: g.error });
      else p.goError = { why: g.error, id: g.id ?? null };
      publish(p);
      return true;
    }
    const r = g.req;
    if (!admitted && admit(text) !== true) return true;
    r.cancel.forEach(id => cancelReq(p, id));
    // (whether it reached the person's screen: a SASS row not in the build they see, or a pane that is closed, does not)
    const shown = r.focus ? jump(r.focus) : null;
    // a want or an add with no id would never run and never be answered: say so (a go of only focus or cancel needs none)
    if (r.id == null && (r.want.length || r.add)) {
      p.goError = { why: `a request with "${r.add ? "add" : "want"}" needs an "id": any string, a new one for each request`,
                    id: null };
      publish(p);
      return true;
    }
    // a request runs once per id: the same go read again (a reload, a second save) changes nothing
    if (r.id == null || p.seen.has(r.id)) { publish(p); return true; }
    refresh(p);
    const le = LE();
    // The accepted files are the agent's own work, which is already part of its view.
    if (!unifiedDiff(p.humanBase, p.files)) { p.sinceAgent = p.lastV; p.sinceN = p.n; }
    const pl = plan(r, { agentOn: agentOn(), allowed: allowedNow(), mode: modeNow(), latest: p.latest,
                         version: p.lastV, dirty: !!(le && le.isDirty && le.isDirty()) });

    const R = { state: startState(pl), mode: pl.mode, done: pl.reused.slice(), pending: pl.run.slice(),
                refused: pl.refused, cancelled: [] };
    if (Object.keys(pl.unfetched).length) R.unfetched = Object.assign({}, pl.unfetched);
    if (r.focus) R.focus = { to: focusText(r.focus), shown: !!shown };
    if (pl.planWhy) R.plan = { ok: false, why: pl.planWhy };
    if (pl.setWhy) R.set = { applied: {}, refused: Object.fromEntries(Object.keys(r.set).map(k => [k, pl.setWhy])) };
    if (pl.addWhy) R.add = { added: [], refused: Object.fromEntries(r.add.map(f => [f, pl.addWhy])) };
    for (const k of pl.reused) if (p.latest[k]) land(R, k, p.latest[k]);   // cheap: a reused result is this request's
    // Newest edit wins: a request that builds newer code supersedes one still waiting that was planned on older code,
    // so one build runs for the newest edit. Nothing of the superseded one runs.
    if (R.state === "queued" && pl.build) supersede(p, r.id);
    addReq(p, r.id, R);
    if (R.state === "queued") {
      // the plan file and the files to add as they are now, read at once: a later write to them is the next request's
      const planText = pl.save ? readFolderText(p.dir, pl.save) : null;
      const addTexts = pl.add ? Promise.all(pl.add.map(f => (Folder.relOk(f) ? readFolderText(p.dir, f) : {}))) : null;
      p.queue.push({ id: r.id, build: pl.build, asked: r.want.some(w => normKind(w) === "build"), version: p.lastV,
                     save: pl.save, planText, get: pl.get, set: pl.set, add: pl.add, addTexts, against: r.against || null });
      pump(p);
    }
    publish(p);
    return pl.off ? "off" : true;
  }
  function refuseRest(R, why) {
    R.pending.forEach((k) => { R.refused[k] = why; });
    R.pending = [];
  }
  function supersede(p, byId) {
    const mark = (R) => {
      R.state = "superseded"; R.by = byId;
      R.why = "request " + byId + " came with newer code before this one started, so its plan, kinds and fetches did not run";
      R.cancelled = R.cancelled.concat(R.pending); R.pending = [];
    };
    p.queue = p.queue.filter((q) => {
      const R = p.requests[q.id];
      // a request that changes settings or adds files still runs, so they apply in order
      if (!R || R.state !== "queued" || q.version === p.lastV || q.set || q.add) return true;
      mark(R);
      return false;
    });
    // the one running but still waiting for the person's work has sent nothing yet
    const a = p.active;
    if (a && !a.sent && !a.cancelled && !a.set && !a.add && a.version !== p.lastV && a.R.state === "running") {
      a.cancelled = true; mark(a.R);
    }
  }
  // A text file in the agent folder by its relative path (a launch plan, or a file to add): {text}, or {why} it could
  // not be read. The cap is the serve's on one project file (serve/project2_store.py _MAX_FILE_BYTES).
  // The File System Access API takes one name per step and refuses ".", ".." and a separator in it, so a walk from the
  // folder's handle stays under that folder; where a link inside the folder leads is the browser's to resolve.
  const FOLDER_FILE_BYTES = 1 << 20;
  async function readFolderText(dir, path) {
    try {
      let d = dir;
      const parts = path.split("/");
      for (const part of parts.slice(0, -1)) d = await d.getDirectoryHandle(part);
      const f = await (await d.getFileHandle(parts[parts.length - 1])).getFile();
      if (f.size > FOLDER_FILE_BYTES) {
        return { why: path + " is " + f.size + " bytes, over the 1 MiB (" + FOLDER_FILE_BYTES + " bytes) the page " +
                      "reads of a folder file, which is also the serve's cap on one project file" };
      }
      return { text: await Folder.utf8FileText(f, path) };      // never with a byte replaced
    } catch (e) {
      return { why: e && e.name === "NotFoundError" ? path + " is not in the agent folder"
        : e && e.name === "SourceNotUtf8" ? e.message
        : path + " could not be read: " + String((e && e.message) || e) };
    }
  }
  // anything out: a build, a press holding the panel, a chain, or a SASS engine's run (one started from the SASS pane
  // holds no panel). Never the Execution pane's spinner: it is a line of words, not a flag.
  const busyNow = () => !!((LE() && LE().isBusy && LE().isBusy()) ||
    (window.LaunchPanel && LaunchPanel.isBusy && LaunchPanel.isBusy()) ||
    (LE() && LE().queue && LE().queue.state && (LE().queue.state() || {}).state === "running") ||
    (window.SassEdit && SassEdit.isBusy && SassEdit.isBusy()) ||
    (window.SassEditor && SassEditor.isBusy && SassEditor.isBusy()));   // a SASS text Apply
  // The page's own work first: a request starts when nothing runs (a build, a press, a chain). With `until`, it waits
  // for that to hold too, `ms` at most (pairTime: the catalog names a build a moment after the build lands).
  async function idle(p, a, until, ms = Infinity) {
    for (const t0 = performance.now(); P === p && !a.cancelled && (busyNow() || (until && !until())) &&
         performance.now() - t0 < ms;) await sleep(150);
  }
  // The page builds and runs nothing until its /api/status read settles (LiveEdit.statusSettled, which editable()
  // reads), and a loaded serve can answer after the agent's go. A request that builds, runs or saves a plan waits for
  // it, up to STATUS_WAIT_MS, saying why. run() then waits for the page's own work (idle). Null, or why it cannot run.
  const STATUS_WAIT_MS = 10000, WAITING = "waiting for the page to reach its serve (/api/status)";
  async function statusWhy(p, a) {
    const settled = LE()?.statusSettled?.();
    if (!settled) return null;
    let got = null;
    await Promise.race([settled.then((st) => { got = { st }; }), sleep(0)]);
    if (!got) {
      const show = (w) => {
        a.R.why = w; publish(p); window.KBusy?.update("pair-wait", { op: "agent request" + (w ? ": " + w : "") }); };
      show(WAITING);
      for (const t0 = performance.now(); !got && P === p && !a.cancelled && performance.now() - t0 < STATUS_WAIT_MS;)
        await sleep(150);
      if (a.R.why === WAITING) show(undefined);
    }
    return !got ? "the serve has not answered /api/status, so the page cannot build or run: send the request again " +
                  "with a new id, or reload the page"
      : !got.st ? "the page could not read the serve's status (/api/status): reload the page, then send the request " +
                  "again with a new id"
      : !got.st.allow_run ? "this serve does not allow builds or runs (its status has allow_run off)" : null;
  }
  // A build, with a fast time riding it when `first` is time: its early run starts with the build's own request. No
  // other kind rides a build, because a step the build's chain fires after the compile is sent after any cancel that
  // came during it; each such kind goes by its own step (runKinds), and `only` keeps the person's armed step off the
  // build meanwhile.
  // A build whose own result brings a file into the build's file set loads the kernel with a new file set, which
  // liveedit.js setKernel takes for another document, so the build reads as stale though no edit came after it:
  // a project file a header includes for the first time. When a file joined the file set and the code is still the
  // code the build took, it builds again, on that file set. The first build's verified reply can land during the second
  // and load the kernel once more, so the second can read as stale too: three builds at most, then the answer stands.
  // (go's add on a kernel of its own builds once, by buildOnce: its own build keeps its document, liveedit.js.)
  // (workingTexts: the build's files.)
  async function build(p, a, first, only) {
    const fileSet = () => Object.keys(LE()?.workingTexts?.()?.files || {});
    const before = fileSet();
    for (let builds = 1; ; builds++) {
      const loop = await buildOnce(p, a, first, only);
      if (P !== p || a.cancelled || builds === 3 || !(loop && loop.build && loop.build.stale)) return loop;
      if (fileSet().every(f => before.includes(f))) return loop;
      // the code may change during the wait (the person types while a riding time holds the page), and a build of
      // newer code would not be this request's: checked after the wait
      const built = a.buildVersion;
      await idle(p, a);
      if (P !== p || a.cancelled) return loop;
      refresh(p);
      if (p.lastV !== built) return loop;
    }
  }
  async function buildOnce(p, a, first, only, add) {
    const le = LE();
    if (!le || !le.recompile) return { why: "this page cannot build" };
    // the person may have started work during the caller's own waits (a plan refresh): a result of theirs that lands
    // while this build is out would read as the build's (answers), so the build refuses then, as a build the page
    // starts beside another does (recompile); a wait here had no end (the plan-read flows in js_filewatch_flows.mjs)
    if (busyNow()) return { why: "the page started a build, a run or a SASS Apply while this request read its plan: " +
                                 "send the request again with a new id, and it waits for that work" };
    const before = le.dispatchSeq ? le.dispatchSeq() : 0;
    // the code this build takes, the files it adds included: its results are this version's (onLoop)
    refresh(p);
    a.buildBefore = before;
    // go's add: the code sent, of which the build holds the files it read (onLoop takes its version from those)
    a.addCode = add ? Object.assign({}, p.files, add.files) : null;
    a.buildVersion = add ? codeVersion(a.addCode) : p.lastV;
    // buildOnly: no armed step of the person's rides it (a plan's build, a workspace's)
    const opts = { fromAuto: true, buildOnly: !!p.workspace || !!only, launch: le.autoBag ? le.autoBag() : undefined };
    if (first === "time") opts.then = "time";
    if (add) opts.add = add;
    // the record of this build, by its dispatch number: a person's build that ends first is not this one
    const wait = nextLoop(p, d => d.seq != null && d.seq === before + 1);
    let r;
    try { r = await le.recompile(opts); } catch (e) { r = undefined; }
    if (r === undefined && !wait.peek()) {
      wait.cancel();
      return { why: "the build did not start: a build was running, or this page cannot build" };
    }
    return await wait.promise;
  }
  // One kind on the cubin on screen (the request built first when its source changed); its loop ends before run() does.
  // The step's own id rides its chain (liveedit.js queue.run): its loop record and results name it, so a person's step
  // that ends meanwhile is never this one's answer.
  let stepN = 0;
  async function step(p, a, k) {
    const le = LE();
    if (!le || !le.queue || !le.queue.run) return { why: "this page cannot run steps" };
    const req = a.req = "pair:" + a.id + ":" + (++stepN);
    const wait = nextLoop(p, d => d.req === req);
    try { await le.queue.run([STEP[k]], stepLaunch(a, k), req); } catch (e) { /* the chain says why in its loop */ }
    finally { a.req = null; }
    if (!wait.peek()) {
      wait.cancel();
      return { why: "it did not start: the page was busy or cannot run" };
    }
    return wait.peek();
  }
  // go's time against an earlier version of the code: one bench_pair of that version's saved state (a) and the code now
  // (b), sent as the Timing tab's Time against… sends it (benchpair.js timeAgainstState), so the person sees its card.
  // It lands as latest.time, with b's time and the pair's call; its one step's record answers settle.
  const CATALOG_WAIT_MS = 10000;
  async function pairTime(p, a) {
    const BP = window.KBenchPair, no = (why) => ({ steps: [{ step: "time", ok: false, why }] });
    if (!BP || !BP.timeAgainstState) return no("this page cannot time two versions in one dispatch");
    refresh(p);
    const vid = p.served.get(a.against);
    if (!vid) return no(unservedWhy(p, a.against));
    // the catalog names the build on screen, and an inline SASS build's patch lands, a moment after the build: the pair
    // waits for them as for the page's own work, with a bound
    await idle(p, a, () => !!shownState(), CATALOG_WAIT_MS);
    if (P !== p) return null;
    if (a.cancelled) return no("the request was cancelled before the pair went out");
    refresh(p);
    if (p.builtVersion !== p.lastV) return no("the code changed before the pair could start: ask again");
    // b is the saved state of the build on screen too, never "the kernel's working copy", which another tab or client
    // building this kernel would change under the pair
    const now = shownState();
    if (!now) return no(patchPending()
      ? "the build on screen is an inline SASS build whose patch has not landed (or was refused), and its marker " +
        "build cannot be timed: ask again once latest.build says the patch landed"
      : "the build on screen has no saved state the pair can pin: the page's catalog named none in " +
        CATALOG_WAIT_MS / 1000 + " s. " + (p.served.has(p.lastV)
          ? "kscope-extra.json's version_ids already names " + p.lastV + ", so the build on screen is another one " +
            "(look mode, or other compiler settings), and asking again is refused the same way: ask the person"
          : "Ask again once kscope-extra.json's version_ids names " + p.lastV + ", the code now's version"));
    if (now === vid) return no("both sides are the same build (" + vid + "): " + a.against + " was built into what is " +
                               "on screen now, so name an earlier version from a state's base, or rebuild first");
    const version = p.lastV;
    let r;
    try { r = await BP.timeAgainstState(vid, now); } catch (e) { r = { ok: false, error: String((e && e.message) || e) }; }
    if (P !== p) return null;
    if (r && r.why) return no(r.why);
    const dg = digest("time", r, { against: a.against });
    // a pair that ran timed b at the saved state it pinned (now), whatever the reply names; a refused one measured none
    p.latest.time = Object.assign({ version, id: idOf("time", r) }, dg,
                                  r && r.ok !== false ? { measured_version_id: now } : {}, { by: "agent" });
    land(a.R, "time", p.latest.time);
    a.last = { kind: "time", ok: dg.ok };
    snapshot(p, { kind: "time", digest: dg, actor: "agent", reqId: a.id, version });
    return { steps: [{ step: "time", ok: dg.ok }] };
  }
  // Why a version has no saved state to time: the page never saw it, or never saw it built.
  function unservedWhy(p, v) {
    const seen = v === p.lastV || Array.from(p.versions.values()).some(s => s.version === v);
    return seen ? "the page has no saved state of " + v + ": it never showed that code built (or the serve kept no " +
                  "state of its build), so build it, then ask again with its version"
      : v + " is not a version of this kernel's code that the page saw built since it paired the folder: name a " +
        "version from a state's base";
  }
  // The SASS of the function on screen for the code now (go "get": ["sass"]): the listing the SASS pane draws, each
  // line's source line as the pane names it (SassPick.listing), and its control bits from the build's flow.
  function sassNow(p, args) {
    const SP = window.SassPick, A = window.AppLive;
    if (!SP || !SP.listing) return { why: "this page has no SASS pane" };
    if (A && A.look && A.look()) return { why: "the page shows a saved state (a look), not the code now" };
    refresh(p);
    if (p.builtVersion !== p.lastV)
      return { why: "the code now is not built, so its SASS is not on screen: ask for build in want first" };
    const preview = previewWhy(shownArtifact());
    if (preview) return { why: preview };
    const fn = A && A.func ? A.func() || null : null;
    let flow = null;
    // eslint-disable-next-line no-undef
    try { const F = fn && typeof functionSection === "function" ? functionSection(fn) : null; flow = F && F.flow; }
    catch (e) { flow = null; }
    const ctrl = flow && Array.isArray(flow.ctrl) ? flow.ctrl : [];
    const word = window.CtrlWait && CtrlWait.control ? CtrlWait.control
      : (ins, c) => (Array.isArray(c) ? c : null);
    const rows = SP.listing({ fileName: (f) => (typeof f === "string" && f ? fileName(f) : f),
                              control: (ins, k) => word(ins, ctrl[k]) });
    const T = window.SassTransfer;
    const out = sassListing(rows, args, T && T.ctrlSpan ? T.ctrlSpan : null);
    if (out.why) return out;
    return Object.assign({ ok: true, schema: "kscope-sass@1", kernel: p.doc, function: fn, version: p.lastV,
                           arch: A && A.arch ? A.arch() || null : null,
                           patch: A && A.activePatch ? A.activePatch() || 0 : 0, legend: SASS_LEGEND }, out);
  }
  // A kind the chain did not run (a skip: no GPU, a refusal) is refused with the chain's words. One whose result went
  // stale under it (a time that rode the build, dropped when the build's views landed) gets one more go on its own.
  function settle(R, k, loop, a) {
    if (R.done.indexOf(k) >= 0 || R.pending.indexOf(k) < 0) return;
    const s = loop && Array.isArray(loop.steps) ? loop.steps.find(x => kindOfStep(x.step) === k) : null;
    const why = (s && s.why) || (loop && (loop.stopped || loop.why)) || "it did not run";
    if (a && !a.retried[k] && /changed while it ran|newer build took over/.test(why)) { a.retried[k] = true; return; }
    R.pending = R.pending.filter(x => x !== k);
    R.refused[k] = why;
  }
  // cheap: time rides the timeline's dispatch on an empty patch stack (with a stack, time compares the original with
  // the patch in rounds the timeline does not run): one dispatch for both (PAIR_LOOP.md next step 7)
  const stackEmpty = () => !(window.SassEdit && SassEdit.stackSummary && SassEdit.stackSummary()) &&
    !Object.values((P && P.files) || {}).some(t => String(t).indexOf("__sass__") >= 0);
  // ...and checks no expected values: with a plan that has some (or one not evaluated yet), time runs on its own
  const noExpected = () => {
    const pl = window.LaunchPanel && LaunchPanel.plan ? LaunchPanel.plan() : null;
    if (!pl || pl.exists === false) return true;
    const sm = pl.summary;
    return !!sm && !(Array.isArray(sm.expected) && sm.expected.length);
  };
  const stepLaunch = (a, k) => {
    if (k !== "ktime" || !a.ride) return null;
    // the bench as the timeline goes out, after any refresh of the plan: one that
    // ktime would cut runs its time on its own after all
    const time = timedBench();
    if (ktimeLeavesOut(time)) { a.ride = false; return null; }
    return { time };
  };
  // ktime's timed base leaves bench.span and bench.pre out (serve/ktime_timed.py _without_named), so a time with
  // either runs on its own rather than riding the timeline
  const ktimeLeavesOut = (bench) => !!bench && typeof bench === "object" && ("span" in bench || "pre" in bench);
  // the bench a time step sends (the panel's timed run: the plan's table, the person's L2 mode), so both measure alike
  function timedBench() {
    try {
      const L = window.LaunchPanel && LaunchPanel.paramsOf ? LaunchPanel.paramsOf("run", { timed: true }) : null;
      return L && L.bench && typeof L.bench === "object" ? L.bench : true;
    } catch (e) { return true; }
  }
  // cheap stops at the first kind that did not pass; fast runs the rest anyway
  function cheapStop(R, a, k) {
    // a kind that compared nothing (ok null) did not fail, so cheap goes on
    if (R.mode !== "cheap" || (a.last && a.last.kind === k && a.last.ok !== false)) return false;
    refuseRest(R, "skipped: " + k + " did not pass (cheap stops at the first failure)");
    return true;
  }
  function workspacePlanError(plan) {
    if (!plan?.exists || plan.generated || !plan.resolved || plan.resolved_stale)
      return 'Save the launch plan before measuring: write launch.toml, then go {"plan": "launch.toml"}';
    if (!plan.summary?.grid || !plan.summary?.block)
      return "The launch plan names no grid or block: set the real ones in launch.toml, then send it with plan";
    if (/PLACEHOLDER/.test(plan.source || ""))
      return "The launch plan still marks a value PLACEHOLDER: set the real value in launch.toml, delete the mark, " +
             "then send it with plan";
    return null;
  }
  // A workspace's plan is its entry's: the Launch pane follows the viewer a moment after a navigation, so wait (up to
  // 10 s) until it holds the entry, or a plan saved or read could land on the kernel the person had open.
  async function onEntry(p) {
    const fn = p.workspace.function;
    for (let i = 0; i < 200 && P === p; i++) {
      if (window.LaunchPanel?.subject?.()?.fn === fn) return true;
      await sleep(50);
    }
    return false;
  }
  const entryWhy = (p) => "the Launch pane did not open the workspace entry " + p.workspace.function;
  async function refreshAgentPlan(p) {
    const lp = window.LaunchPanel;
    if (!lp?.refreshPlanForAgent) return p.workspace ? "The launch plan is unavailable" : null;
    try {
      const plan = await lp.refreshPlanForAgent();
      return p.workspace ? workspacePlanError(plan) : null;
    } catch (e) { return e.message || String(e); }
  }
  // go's add, first in a request: the files the agent wrote in the folder join the kernel, all of them or none. A target
  // of a project gets them as a file the person adds in Files & targets does (projectdialog.js mutate): one
  // project_load, one project_save guarded by expect_updated_ns, then kscope:project-built, which every surface follows,
  // so each file opens as a source tab, and the document's extra.agent_files lists what add made. A kernel of its own
  // (made by New, kernel_new or a recompile) has no project document: its files are its build's, so the add is one build
  // of its files and the new ones through the page's own route (livebuild.js opts.add), which saves them when it
  // passes, and which is the request's build (a compiler setting the request sets builds again after it). Either way
  // the folder's manifest then names them, so the watch reads them like the rest (pairfolder.js filesAdded). A refused
  // name, save or build adds none and refuses the rest of the request, fetches included. Such a kernel is the files its
  // build reads, so a file the build did not read is refused, and only then can the others be added beside it.
  // -> true when files were added.
  const TAB_WAIT_MS = 10000;
  async function addFiles(p, a) {
    const R = a.R, names = a.add, subject = window.KSubject?.current?.() || {}, own = !Folder.ofProject(subject);
    const all = (why) => Object.fromEntries(names.map(f => [f, why]));
    const refuse = (refused) => {
      const why = ADD_WHY.rest;
      R.add = addAnswer(names, refused);
      if (a.save) R.plan = { ok: false, why };
      if (a.asked && !has(R.refused, "build")) R.refused.build = why;
      if (a.set) R.set = { applied: {}, refused: Object.fromEntries(Object.keys(a.set).map(k => [k, why])) };
      if (a.get.length) R.unfetched = Object.assign(R.unfetched || {}, Object.fromEntries(a.get.map(g => [g.key, why])));
      refuseRest(R, why);
      for (const f of p.adding ? names : []) delete p.adding[f];
      if (p.adding && !Object.keys(p.adding).length) p.adding = null;
      publish(p);
      return false;
    };
    const pid = subject.project, texts = await a.addTexts;
    let doc = null;
    if (own) refresh(p);
    else {
      let j = null;
      try { j = (await Panes.httpPost("api/project_load", { id: pid }, AGENT_MARK())).json; } catch (e) { j = null; }
      if (P !== p) return false;
      doc = j && j.ok ? j.project : null;
      if (!doc) return refuse(all("the page could not read the project " + pid + ": " + ((j && j.error) || "no reply")));
    }
    const refused = addRefusals(names, Object.keys((own ? p.files : doc.files) || {}), FW()?.state?.().pair?.plans || []);
    names.forEach((f, i) => { if (!has(refused, f) && texts[i].why) refused[f] = texts[i].why; });
    if (Object.keys(refused).length) return refuse(refused);
    const added = Object.fromEntries(names.map((f, i) => [f, norm(texts[i].text)]));
    let made = names;                   // the files the kernel holds now
    let main = null;
    if (own) {
      // The kernel's files as its build names them (a one-file kernel's, its artifact's file name). One made from a
      // file elsewhere (an absolute path, or one above its folder) has another name in the folder, and a build of it
      // with new files would rename the person's file to that.
      const paths = Object.keys(LE()?.workingTexts?.()?.files || {});
      const one = paths.length === 1 && paths[0] === "";
      main = one ? window.AppLive?.artifact?.()?.data?.files?.[0]?.path || "" : paths[0];
      const away = (one ? [main] : paths).find(f => !Folder.relOk(f));
      if (away !== undefined) return refuse(all(ADD_WHY.away + " (" + (away || "its source has no file name") + ")"));
      // (a build waits for the page's /api/status, as every request's does)
      const cannot = await statusWhy(p, a);
      if (P !== p) return false;
      if (cannot) return refuse(all(ADD_WHY.build + " (" + cannot + ")"));
    }
    // each file's arrival as a source tab is the agent's change, whenever it comes (refresh)
    p.adding = Object.assign(p.adding || {}, added);
    if (own) {
      // One build, judged on itself (buildOnce: the build that reshapes the kernel stays its document's own, so it never
      // reads as a newer edit and is never built again, liveedit.js setKernel). It is unphased, so nothing of it shows
      // before the serve verified and saved it, and the serve saves it whatever the page does next, so the page loads it
      // whenever it still shows the kernel (`adopted`), over the person's typing too, which stays their newer edit. The
      // files that build read are then added; one it did not read is not the kernel's, which is the files its build
      // reads. A build the serve did not save adds nothing.
      stepBegin(p, a, "build");
      const loop = await buildOnce(p, a, null, true, { main, files: added });
      stepEnd(p, a);
      if (P !== p) return false;
      const b = loop && loop.build, why = builtWhy(a, loop);
      const saved = !!b && (b.ok === true || (b.stale === true && b.stage === "done")), held = saved && b.adopted;
      const read = held ? LE()?.workingTexts?.()?.files || {} : {};
      made = names.filter(f => has(read, f));
      if (held) {
        // the request's build was this one, unless a compiler setting of the request comes after it (set runs next)
        a.build = false;
        if (!(a.set && Object.keys(a.set).some(id => window.KSettings?.spec?.(id)?.build))) a.asked = false;
      }
      if (!made.length) {
        // a build that failed gives its own words: the compiler's first error, else the serve's
        const words = b ? "the build failed: " + whyOf({ error: b.stderr, stage: b.error || b.stage }) : why;
        if (a.asked) R.refused.build = saved ? ADD_WHY.rest : words;
        return refuse(all(!saved ? ADD_WHY.build + " (" + words + ")" : held ? ADD_WHY.unread : ADD_WHY.unloaded));
      }
      if (why) refuseRest(R, why);
    } else {
      for (const f of names) doc.files[f] = { content: added[f] };
      const tagged = listOf(doc.extra && doc.extra.agent_files).concat(names);
      doc.extra = Object.assign({}, doc.extra, { agent_files: Array.from(new Set(tagged)).sort() });
      const req = { id: pid, project: doc };
      if (typeof doc.updated_ns === "number") req.expect_updated_ns = doc.updated_ns;
      let s = null;
      try { s = (await Panes.httpPost("api/project_save", req, AGENT_MARK())).json; } catch (e) { s = null; }
      if (P !== p) return false;
      if (!s || !s.ok) return refuse(all(s && s.stage === "conflict" ? ADD_WHY.moved
        : !s ? "the serve did not answer the project save" : (s.error || "the serve refused the project save") +
          (s.hint ? " " + s.hint : "") + (s.code ? " (" + s.code + ")" : "")));
      // the tabs open a moment after the event (app_load.js refreshProjectFiles)
      try { document.dispatchEvent(new CustomEvent("kscope:project-built", { detail: { project: pid } })); }
      catch (e) { /* a listener threw: not the pair's to answer */ }
    }
    const shown = () => { const w = LE()?.workingTexts?.({ project: true })?.files; return !!w && made.every(f => has(w, f)); };
    for (const t0 = performance.now(); P === p && !shown() && performance.now() - t0 < TAB_WAIT_MS;) await sleep(50);
    if (P !== p) return false;
    refresh(p);
    // (a file a kernel of its own's build did not read, beside files it did)
    const unread = names.filter(f => !made.includes(f));
    for (const f of p.adding ? unread : []) delete p.adding[f];
    R.add = { added: made.slice(), refused: Object.fromEntries(unread.map(f => [f, ADD_WHY.unread])) };
    agentToast("Agent added " + made.join(" · "));
    publish(p);
    await FW()?.pairFilesAdded?.(made);
    return P === p;
  }
  // go's set, first in a request after add: each row through the same set a person's control uses (KSettings.agentSet),
  // so the page shows it at once, and the person sees the agent did it: a line in the toast, a flash of the control on
  // screen, and the settings dialog's agent mark. An id from before a rename is read as what it became first
  // (KSettings.agentIds), so its spec decides whether the kinds wait for a build.
  // -> false when a setting did not land, so the kinds would run under the old one (they are refused instead).
  async function applySettings(p, a) {
    const KS = window.KSettings, applied = {}, refused = {};
    const set = KS && KS.agentIds ? KS.agentIds(a.set) : a.set;
    for (const id of Object.keys(set)) {
      const r = KS && KS.agentSet ? KS.agentSet(id, set[id]) : { why: "this page has no settings" };
      if (r.why) refused[id] = r.why; else applied[id] = r.value;
    }
    // a pane row's owner may still be saving (the compiler card writes the build record): the kinds wait for it
    const late = KS && KS.agentSettled ? await KS.agentSettled(Object.keys(applied), SETTLE_MS) : {};
    for (const id of Object.keys(late)) { refused[id] = late[id]; delete applied[id]; }
    for (const id of Object.keys(applied)) { try { applied[id] = KS.get(id); } catch (e) { /* as set */ } }
    a.R.set = { applied, refused };
    const ids = Object.keys(applied);
    if (ids.length) showSettings(ids, applied);
    // a build input changed (compiler flags, registers): the kinds run on a build of it
    if (a.R.pending.length && ids.some((id) => KS.spec && KS.spec(id) && KS.spec(id).build)) a.asked = true;
    const ok = !Object.keys(refused).length;
    if (!ok && a.R.pending.length) refuseRest(a.R, "a setting did not land: " + Object.keys(refused).join(", "));
    publish(p);
    return ok;
  }
  const SETTLE_MS = 15000;
  function settingWords(id, v) {
    const KS = window.KSettings, s = KS && KS.spec ? KS.spec(id) : null;
    if (!s) return id;
    let t = v;
    if (s.type === "bool") t = v ? "on" : "off";
    else if (s.type === "select") { const o = KS.optionsOf(s).find(x => x.v === v); t = o ? o.l : v; }
    else if (v && typeof v === "object") t = "changed";
    return s.label + ": " + (t === "" || t == null ? "blank" : String(t));
  }
  function showSettings(ids, applied) {
    agentToast("Agent set " + ids.map(id => settingWords(id, applied[id])).join(" · "));   // (the flash shows anyway)
    for (const id of ids)
      document.querySelectorAll(`[data-setting="${CSS.escape(id)}"]`).forEach((el) => {
        if (!el.getClientRects().length) return;
        el.classList.remove("agent-set");
        void el.offsetWidth;            // restart the flash on a second set
        el.classList.add("agent-set");
        setTimeout(() => el.classList.remove("agent-set"), 2600);
      });
  }
  // A request: its new files first (go "add"), its settings next (go "set"), then its plan saved (go "plan"), then its
  // kinds, then its fetches (go "get"), which run whatever happened before them, so a refusal's reason and an older
  // result still come back, unless its add was refused, which refuses the whole request.
  async function run(p, a) {
    try {
      const why = a.save || a.R.pending.length || a.build || a.asked ? await statusWhy(p, a) : null;
      await idle(p, a);
      if (P !== p || a.cancelled) return;
      a.sent = true;                    // from here it dispatches: a newer request no longer supersedes it
      if (a.add && !(await addFiles(p, a))) { a.get = []; return; }
      if (P !== p || a.cancelled) return;
      if (a.set && (!(await applySettings(p, a)) || P !== p || a.cancelled)) return;
      if (why) {                        // its settings and fetches still go
        if (a.save) a.R.plan = { ok: false, why };
        if (a.asked) a.R.refused.build = why;
        refuseRest(a.R, why);
        return;
      }
      if (a.save && !(await saveStep(p, a))) return;
      if (a.R.pending.length || a.build || a.asked) await runKinds(p, a);
    } finally {
      if (P === p && !a.cancelled && a.get.length) await fetchAll(p, a);
    }
  }
  // The plan names the kernel's function, so an edited or unbuilt kernel builds first. The plan goes through the
  // Launch pane (its owner), which shows it; a refused or broken plan refuses the request's kinds.
  async function saveStep(p, a) {
    const R = a.R, le = LE();
    const refuse = (why) => { R.plan = Object.assign({ ok: false, why }, R.plan && R.plan.file ? { file: R.plan.file } : {});
                              refuseRest(R, "the launch plan was not saved: " + why); return false; };
    const dirty = !!(le && le.isDirty && le.isDirty()) || !!window.AppLive?.artifact?.()?.data?.unbuilt;
    if (dirty || a.asked) {
      stepBegin(p, a, "build");
      const loop = await build(p, a, null, true);
      stepEnd(p, a);
      if (P !== p) return false;
      const why = builtWhy(a, loop);    // (a cancel lets the build out finish, so its failure is still the request's)
      a.asked = false;
      if (a.cancelled) return false;
      if (why) return refuse(why);
      await idle(p, a);
    }
    const got = await a.planText;
    // the page may have left the kernel, or the request been cancelled, during any wait above: then nothing is saved
    if (P !== p || a.cancelled) return false;
    if (p.workspace) {
      window.KSubject?.navigate?.({ kernel: p.workspace.function });
      if (!await onEntry(p)) return P === p && !a.cancelled && refuse(entryWhy(p));
    }
    if (P !== p || a.cancelled) return false;
    if (got.why) return refuse(got.why);
    const lp = window.LaunchPanel;
    if (!lp || !lp.planForAgent) return refuse("this page has no launch plan pane");
    let r;
    // (no await since the check above: the pane holds the agent's kernel, because leaving it detaches the pair)
    try { r = await lp.planForAgent(got.text); }
    catch (e) { return refuse(String((e && e.message) || e)); }
    if (P !== p) return false;
    const file = await writeResult(p, a, "plan-save", r);
    R.plan = { ok: !!(r && r.ok), file };
    if (!r || !r.ok) return refuse((r && r.error) || "the server refused the plan");
    return true;
  }
  // A request's build: a.built when it built this code (a newer edit's build did not), else why not, which a build the
  // agent asked for names in refused.build, so a request of a build alone that has none ends refused.
  function builtWhy(a, loop) {
    const b = loop && loop.build;
    a.built = !!b && b.ok === true && b.stale !== true;
    if (a.built) return null;
    const why = !b ? (loop && loop.why) || "the build did not start" : b.stale ? "a newer edit took over the build" : "the build failed";
    if (a.asked) a.R.refused.build = why;
    return why;
  }
  // A cancellation allows the current GPU operation to finish. Publish the step and its start time so an
  // agent can tell a slow build from a stuck request even when there are no more pending operations.
  function stepBegin(p, a, current, now) {
    a.current = current; a.live = true;
    a.R.now = { kind: now || current, since: new Date().toISOString() };
    if (P === p) publish(p);
  }
  // (published at once, so the state stops naming a step that ended while the request waits on; a pair the page let
  // go publishes nothing more, because its picture would land over the next pair's)
  function stepEnd(p, a) { a.current = null; a.live = false; a.R.now = null; if (P === p) publish(p); }
  // Build once when the source changed (the first kind rides the build), then each kind on that build, in order.
  async function runKinds(p, a) {
    const R = a.R;
    if (!p.workspace && R.pending.length) {
      const why = await refreshAgentPlan(p);
      if (P !== p || a.cancelled) return;     // the page left the kernel meanwhile: its build is not this request's
      if (why) { refuseRest(R, why); return; }
    }
    if (R.mode === "cheap" && R.pending.indexOf("time") >= 0 && R.pending.indexOf("ktime") >= 0 && stackEmpty() &&
        noExpected() && !a.against && !ktimeLeavesOut(timedBench())) {
      a.ride = true;                    // the timeline goes first and times; time runs alone only if it did not ride
      R.pending = ["ktime"].concat(R.pending.filter(k => k !== "ktime"));
    }
    // A request planned while the code had changed wanted a build of it, and a build that passed since (an earlier
    // request's, or the person's) is that build when it is the newest one sent and the editor still holds its code,
    // so the kinds run on its cubin. One planned on clean code builds too once the newest build sent is not that (a
    // build the person undid installed its code anyway, or one failed). A build the agent asked for runs anyway.
    const le = LE(), dirty = !!(le && le.isDirty && le.isDirty()) || !!window.AppLive?.artifact?.()?.data?.unbuilt;
    refresh(p);
    const lb = p.lastBuild, sent = le && le.dispatchSeq ? le.dispatchSeq() : null;
    const built = !dirty && !!(lb && lb.ok && lb.version === p.lastV && sent != null && lb.seq === sent);
    if (dirty || a.asked || (a.build ? !built : !!lb && !built)) {
      // only a fast time rides the build (build), and not one against an earlier version (pairTime): what is on the GPU
      // during the build is that time or nothing, so a cancel meanwhile cancels every other kind before it is sent
      const k = !p.workspace && R.mode === "fast" && R.pending[0] === "time" && !a.against ? "time" : null;
      a.last = null; stepBegin(p, a, k, "build");
      const loop = await build(p, a, k, !k && R.pending.length > 0);
      stepEnd(p, a);
      if (P !== p) return;
      const why = builtWhy(a, loop);
      if (why) { refuseRest(R, why); return; }
      if (k) { settle(R, k, loop, a); if (R.pending[0] !== k && cheapStop(R, a, k)) return; }
      if (R.pending.length) await idle(p, a);
      if (P !== p || a.cancelled) return;
    }
    let entry = false;
    if (p.workspace && !window.AppLive?.artifact?.()?.data?.unbuilt) {
      const functions = window.AppLive?.artifact?.()?.data?.functions || {};
      if (!Object.prototype.hasOwnProperty.call(functions, p.workspace.function)) {
        refuseRest(R, "The workspace entry is not in this build: " + p.workspace.function);
        return;
      }
      window.KSubject?.navigate?.({ kernel: p.workspace.function });
      entry = true;
    }
    if (p.workspace && R.pending.length) {
      if (entry && !await onEntry(p)) { if (P === p && !a.cancelled) { refuseRest(R, entryWhy(p)); publish(p); } return; }
      if (P !== p || a.cancelled) return;
      const why = await refreshAgentPlan(p);
      if (P !== p || a.cancelled) return;
      if (why) { refuseRest(R, why); publish(p); return; }
    }
    while (P === p && !a.cancelled && R.pending.length) {
      const k = R.pending[0];
      a.last = null; stepBegin(p, a, k);
      const loop = k === "time" && a.against ? await pairTime(p, a) : await step(p, a, k);
      stepEnd(p, a);
      if (P !== p) return;
      settle(R, k, loop, a);
      if (R.pending[0] !== k && cheapStop(R, a, k)) return;
      if (R.pending.length) await idle(p, a);
    }
  }
  async function pump(p) {
    if (P !== p || p.active || !p.queue.length) return;
    const q = p.queue.shift();
    const R = p.requests[q.id];
    if (!R || R.state !== "queued") { pump(p); return; }
    const a = p.active = { id: q.id, R, build: q.build, asked: !!q.asked, running: true, cancelled: false, last: null,
                           retried: {}, save: q.save || null, planText: q.planText, get: q.get || [], version: q.version,
                           set: q.set || null, add: q.add || null, addTexts: q.addTexts, sent: false,
                           against: q.against || null };
    R.state = "running";
    a.startedAt = performance.now();
    if (window.KBusy) KBusy.begin("pair-wait", {op:"agent request", t0:a.startedAt, quiet:true, pane:"orig", alive:() => p.active === a});
    publish(p);
    try { await run(p, a); }
    catch (e) { R.why = String((e && e.message) || e); }
    finally {
      a.running = false; a.live = false; R.now = null;
      if (R.state === "running") {
        if (R.pending.length) refuseRest(R, P === p ? "it did not run" : "the page left the kernel");
        // nothing ran (every kind skipped or refused, no build asked, no setting changed): refused, not done; a request
        // of settings alone that changed none is refused too, and so is one whose add was refused
        const setNone = !!R.set && !Object.keys(R.set.applied).length;
        const setOnly = setNone && Object.keys(R.set.refused).length && !a.get.length && !a.save;
        R.state = (R.add && !R.add.added.length) ||
          (!R.done.length && !a.built && (!R.set || setNone) && (Object.keys(R.refused).length || setOnly))
          ? "refused" : "done";
      }
      if (p.active === a) { p.active = null; window.KBusy?.end("pair-wait"); }
      publish(p);
      try { await sweep(p); } catch (e) { /* tried again after the next request */ }
      setTimeout(() => { pump(p); }, 0);
    }
  }
  // ------------------------------------------------------------------ focus, both ways
  // The row flashes once, then keeps a bar at its left a few seconds (filewatch.css), as the source line does.
  let flashed = null, flashTimer = 0;
  function flash(el) {
    if (!el) return;
    if (flashed && flashed !== el) flashed.classList.remove("pair-flash", "pair-at");
    el.classList.remove("pair-flash");
    void el.offsetWidth;            // restart the animation
    el.classList.add("pair-flash", "pair-at");
    flashed = el;
    clearTimeout(flashTimer);
    flashTimer = setTimeout(() => { el.classList.remove("pair-flash", "pair-at"); if (flashed === el) flashed = null; }, 6000);
  }
  function tabOf(file) {
    const fw = FW();
    const viaRow = fw && fw.tabOfName ? fw.tabOfName(basename(file)) : null;
    if (viaRow) return viaRow;
    const tabs = Array.from(document.querySelectorAll("#origTabs .file-tab[data-file]"))
      .filter(b => !b.classList.contains("ft-lib")).map(b => b.dataset.file);
    if (tabs.indexOf(file) >= 0) return file;
    const same = tabs.filter(t => basename(t) === basename(file));
    return same.length === 1 ? same[0] : null;     // a name the kernel does not have is no tab, even beside one tab
  }
  function jumpSource(file, line) {
    if (!window.SrcView || !SrcView.isReady || !SrcView.isReady()) return false;
    const tab = tabOf(file);
    if (!tab && basename(file) !== basename(currentTab() || file)) return false;   // a file this kernel does not have
    try {
      // eslint-disable-next-line no-undef
      if (tab && typeof setActiveFile === "function" && typeof activeFile !== "undefined" && activeFile !== tab) setActiveFile(tab);
    } catch (e) { /* a single-file document has no tab strip */ }
    // a scroll and a flash, never the cursor: the person's cursor stays theirs (human_focus)
    SrcView.revealLine(line);
    if (SrcView.flashLine) SrcView.flashLine(line);
    return lineShown(line);
  }
  // Whether the person sees the source line now: the file has it, and the page's topmost element at its start is the
  // editor, so a line past the end, or an editor hidden or covered, is not seen.
  function lineShown(line) {
    if (document.visibilityState === "hidden") return false;
    const lines = (SrcView.getText ? SrcView.getText() : "").split("\n");
    if (!(line >= 1 && line <= lines.length) || !SrcView.pixelAt) return false;
    // pixelAt reveals the line's start, which the jump just scrolled to: at most it brings column 1 into view
    let p = null;
    try { p = SrcView.pixelAt(lines.slice(0, line - 1).reduce((n, l) => n + l.length + 1, 0)); } catch (e) { p = null; }
    const ed = document.getElementById("mon"), at = p && document.elementFromPoint(p.x + 2, p.y);
    return !!(at && ed && ed.contains(at));
  }
  function jumpSass(pc) {
    const want = parseInt(pc, 16);
    let row = null;
    try {
      const insns = typeof sassInsns !== "undefined" && Array.isArray(sassInsns) ? sassInsns : [];
      const i = insns.findIndex(x => x && (x.addr >>> 0) === want);
      if (i >= 0 && window.Panes && Panes.rowFor) row = Panes.rowFor("#sass", i);
    } catch (e) { row = null; }
    if (!row) {
      const a = document.querySelector(`#sass .g-addr[data-address="${pc}"]`);
      row = a ? a.closest(".row") : null;
    }
    if (!row) return false;
    // Pass the focused row to scrollIntoBand so the flash is visible.
    if (window.Panes && Panes.scrollIntoBand) Panes.scrollIntoBand(row, [row]);
    else row.scrollIntoView({ block: "center" });
    flash(row);
    return onScreen(row);
  }
  // Whether the person sees the row now: the page is in front, the row's middle is inside its pane's client area
  // (its scrollbars left out), and across the part of the row inside that area (the pane may be scrolled sideways)
  // the page's topmost element is the row at one point at least, or, while a pending inline SASS patch veils the
  // listing so that it takes no pointer, the pane itself. A row scrolled out of its pane, or under a panel over the
  // list (the SM Latency Model) or a popover, is not seen.
  function onScreen(row) {
    if (document.visibilityState === "hidden") return false;
    const r = row.getBoundingClientRect();
    if (!r.width || !r.height || getComputedStyle(row).visibility === "hidden") return false;   // a reload hides it
    const pane = row.closest("#sassPane");
    if (!pane) return false;
    const b = pane.getBoundingClientRect(), cl = b.left + pane.clientLeft, ct = b.top + pane.clientTop;
    const left = Math.max(r.left, cl), right = Math.min(r.right, cl + pane.clientWidth), y = r.top + r.height / 2;
    if (right - left < 4 || y < ct || y > ct + pane.clientHeight) return false;
    const veiled = pane.classList.contains("insass-veiled");
    return [left + 4, (left + right) / 2, right - 4].some(x => {
      const at = document.elementFromPoint(x, y);
      return !!at && (row.contains(at) || (veiled && at === pane));
    });
  }
  function jump(focus) {
    const f = focusOf(focus);
    if (!f) return false;
    return f.kind === "source" ? jumpSource(f.file, f.line) : jumpSass(f.pc);
  }
  function noteFocus(s) {
    const p = P;
    if (!p || !s || s === p.humanFocus) return;
    p.humanFocus = s;
    publish(p);
  }
  function currentTab() {
    try { if (typeof activeFile !== "undefined" && activeFile) return activeFile; } catch (e) { /* not loaded */ }
    const fw = FW();
    return fw && fw.mainTab ? fw.mainTab() : "";
  }
  function wireFocus() {
    if (window.SrcView && SrcView.onCursor)
      SrcView.onCursor((line) => {
        const fw = FW(), tab = currentTab();
        const name = (fw && fw.nameOfTab && fw.nameOfTab(tab)) || tab || "main";
        noteFocus(name + ":" + line);
      });
    document.addEventListener("kscope:pin-changed", () => {
      const el = window.Panes && Panes.pinnedElement ? Panes.pinnedElement() : null;
      const row = el && el.closest ? el.closest("#sass .row") : null;
      const a = row && row.querySelector(".g-addr[data-address]");
      if (a) noteFocus("sass:" + a.dataset.address);
    });
  }

  // ------------------------------------------------------------------ the folder
  // The agent's place as the folder's last publication left it, for a page that reloaded (docs/PAIR_LOOP.md "Reloads"):
  // the saved state of each version it saw built, what the person's edits are measured from, and the code of the agent's
  // view and the code on screen then, as bases by version. A page that kept its own session keeps it.
  function resumeFrom(p, x) {
    const ids = x.version_ids && typeof x.version_ids === "object" ? x.version_ids : {};
    for (const v of Object.keys(ids)) if (typeof ids[v] === "string" && !p.served.has(v)) p.served.set(v, ids[v]);
    if (p.humanBase || !x.version || !x.sources || typeof x.sources !== "object") return;
    const held = x.human_base && typeof x.human_base === "object" ? x.human_base : null;
    const base = held || x.sources, at = Date.now();
    // Only an edit the agent has not seen needs its measure back: with none, the code on screen is the agent's view, as
    // for a folder picked for the first time, whatever the agent wrote while the page was away.
    if (held) {
      p.humanBase = held;
      p.sinceAgent = String(x.since_agent || "").replace(/:\d+$/, "") || codeVersion(held);   // (an older token)
    }
    // with none, since_agent is still the code's version at the agent's last request, not the code the editor shows
    // before the folder's first read lands (attach)
    else if (typeof x.since_agent === "string" && x.since_agent) p.resumedSince = x.since_agent.replace(/:\d+$/, "");
    p.resumed = { version: x.version, files: x.sources, held: !!held };
    p.backHash = x.written_back && typeof x.written_back === "object" ? Object.assign({}, x.written_back) : {};
    // each file's text at the last publication, which its first read after the reload lands instead of the folder's
    // while the person's edits are held back (personText), one file at a time, so it outlives the first file's change
    p.personHeld = held ? Object.assign({}, x.sources) : null;
    // A base of the code on screen stays good from the first publication after the agent's last change, as before the
    // reload, never by its version alone: a reload forgets the agent's edits that setSince replays, so a base from
    // before the agent's change, then the person's undo, would put the agent's change back. An older extra
    // file without it keeps only the bases published after the reload.
    const first = Number(x.agent_seq);
    p.agentSeq = Number.isInteger(first) && first > 0 ? first : p.seq + 1;
    p.agentN = p.lastAgentN ?? 0;
    // the newest base before the reload stays the newest until the first publication, so a go that waited through the
    // reload with it is answered
    if (typeof x.base === "string" && !p.base) {
      p.base = x.base;
      p.versions.set(x.base, { n: p.n, version: x.version, files: x.sources, at });
    }
    for (const v of [String(x.since_agent || "").replace(/:\d+$/, ""), codeVersion(base)])
      if (v && v !== x.version) p.versions.set(v, { n: 0, version: v, files: base, at });
  }
  // The page learns a run's id only from the run's reply, which a reload loses, so it cannot tell a kind that ran on
  // without it from one that never started: the words hold for both.
  const RELOADED = "the page reloaded before this request finished, so it may or may not have started a run: send it " +
    "again with a new id";
  async function restore(p) {
    delete p.resumedSince;               // (only this read back's since_agent reaches attach, resumeFrom)
    // a file that is not there is null; one that is there but cannot be read throws
    const read = async (name) => {
      try { return JSON.parse(await (await (await p.dir.getFileHandle(name)).getFile()).text()); }
      catch (e) { if (e && e.name === "NotFoundError") return null; throw e; }
    };
    // a folder with no state yet starts one; a state that is there but cannot be read is refused (attach), and so is
    // one of a later kscope-pair schema, whose answered requests this page would otherwise run again
    const doc = await read(STATE);
    if (doc && /^kscope-pair@/.test(String(doc.schema)) && doc.schema !== "kscope-pair@1" && doc.schema !== "kscope-pair@2")
      throw new Error("it is " + doc.schema + ", which this page does not read: reload the page");
    // A split state (kscope-pair@2) keeps its baselines in the extra file, which names its kernel: an extra of the
    // state's kernel gives them, also one a publication wrote before its state write was refused (the extra goes
    // first). An extra that is missing, unreadable or of another kernel gives none, as a state written before
    // baselines did.
    let picture = doc;
    if (doc && doc.schema === "kscope-pair@2") {
      const extra = await read(EXTRA).catch(() => null);
      picture = extra && extra.kernel === doc.kernel ? extra : {};
      doc.baselines = picture.baselines || null;
    }
    if (doc && (doc.schema === "kscope-pair@1" || doc.schema === "kscope-pair@2")) {
      p.seq = Math.max(p.seq, Number(doc.seq) || 0);
      // the requests are the folder's (its go is shared): kept whatever kernel answered them, so none runs twice, and
      // so is the id last read, which the 20 requests listed may not name and the next write keeps
      if (typeof picture.go_read === "string") p.seen.add(p.goRead = picture.go_read);
      const reqs = doc.requests && typeof doc.requests === "object" ? doc.requests : {};
      for (const id of Object.keys(reqs)) {
        const r = reqs[id] || {};
        const R = { state: String(r.state || "done"), mode: r.mode === "cheap" ? "cheap" : "fast",
                    done: listOf(r.done).map(String), pending: listOf(r.pending).map(String),
                    refused: Object.assign({}, r.refused || {}), cancelled: listOf(r.cancelled).map(String) };
        if (r.why) R.why = String(r.why);
        if (r.by) R.by = String(r.by);
        if (r.plan && typeof r.plan === "object") R.plan = Object.assign({}, r.plan);
        if (r.files && typeof r.files === "object") R.files = Object.assign({}, r.files);
        if (r.pages && typeof r.pages === "object") R.pages = Object.assign({}, r.pages);
        if (r.not_fetched && typeof r.not_fetched === "object") R.unfetched = Object.assign({}, r.not_fetched);
        if (r.set && typeof r.set === "object")
          R.set = { applied: Object.assign({}, r.set.applied || {}), refused: Object.assign({}, r.set.refused || {}) };
        if (r.add && typeof r.add === "object")
          R.add = { added: listOf(r.add.added).map(String), refused: Object.assign(Object.create(null), r.add.refused) };
        if (r.results && typeof r.results === "object") R.results = Object.assign({}, r.results);
        if (DONE.indexOf(R.state) < 0) { refuseRest(R, RELOADED); R.state = "stopped"; }
        addReq(p, id, R);
      }
      // results and the focus are the kernel's
      if (doc.kernel === p.doc) {
        for (const k of LATEST) {
          const e = doc.latest && doc.latest[k];
          if (e && typeof e === "object" && e.version) p.latest[k] = e;
        }
        const t = p.latest.time;
        // each launch keeps its baseline; a state written before times named their launch keeps none
        p.baselines = baselinesAfter(Array.isArray(doc.baselines) ? doc.baselines : [], null, null);
        p.humanFocus = doc.human_focus || null;
        resumeFrom(p, picture);
      }
    }
    const d = await histDir(p, false);
    const names = d ? (await listNames(d)).filter(ringOwn).sort() : [];
    p.history = names.length ? HIST + "/" + names[names.length - 1] : null;
    p.previous = names.length > 1 && ringKeep(setting("pair.history")) > 1 ? HIST + "/" + names[names.length - 2] : null;
  }
  async function sameDir(a, b) {
    try { return !!(a && b && a.isSameEntry && await a.isSameEntry(b)); } catch (e) { return false; }
  }
  // The file watch hands over the agent folder of the document on screen (null: none, or the page left it).
  async function attach(dir, workspace) {
    const doc = LE() && LE().artifactName ? LE().artifactName() : null;
    // the folder on screen, or the one attaching, picked again: the newest pick, so a comparison under way stops
    if (P && P.dir === dir && P.doc === doc) { attachGen++; return; }
    if (pairing && pairing.dir === dir && pairing.doc === doc) { attachGen++; return pairing.ready; }
    const gen = ++attachGen;
    // The same folder picked again (the picker hands out a new handle each time): the pair goes on as it is, or the one
    // still reading its state back does. The watch's poll waits while the two are compared (attaching).
    const q = P && !P.refused ? P : pairing;
    if (q && dir && q.doc === doc) {
      checking = gen;
      let same = false;
      try { same = await sameDir(q.dir, dir); } finally { if (checking === gen) checking = 0; }
      if (gen !== attachGen) return;            // a detach (the page left) or a newer attach came meanwhile
      if (same && (P === q || pairing === q)) { q.dir = dir; return P === q ? undefined : q.ready; }
    }
    detach();
    if (!dir || !doc) return;
    const resumedGen = attachGen;
    const saved = sessions.get(doc);
    const p = saved && (saved.dir === dir || await sameDir(saved.dir, dir)) ? saved : fresh(dir, doc);
    if (resumedGen !== attachGen) return;
    p.dir = dir; p.closing = false; p.refused = null; p.error = null;
    p.whole = true;                   // (so a heartbeat never rewrites a state from before this attach)
    sessions.set(doc, p);
    if (workspace) p.workspace = workspace;
    // The pair is the page's only once the folder's state is read back, so nothing runs against an empty pair (an
    // answered id again) or writes it over the folder's state. The watch reads nothing from the folder meanwhile
    // (filewatch.js tick), and a result that lands waits in p.held with the code it is of. The pair the page left
    // writes its last picture first (one folder may serve two kernels in turn).
    pairing = p;
    p.ready = (async () => {
      await closing;
      if (pairing !== p) return;
      try { await restore(p); }
      catch (e) {
        // the folder's answered ids are unknown, so the page answers none rather than run one twice or write over them
        p.refused = "the agent folder's kscope-state.json could not be read back (" + String((e && e.message) || e) +
                    "), so the page answers none of its requests. Fix or delete the file, then pick the folder again";
        p.error = p.refused;
      }
    })();
    let mine = false;
    try { await p.ready; } finally { mine = pairing === p; if (mine) pairing = null; }
    if (!mine) return;              // a newer attach, or a detach, took over meanwhile
    P = p;
    if (p.refused) return;          // status() says why
    // the person's typing a reload held back goes back into the editors before the first look and publication, so the
    // picture never shows the store's older text as the code on screen (filewatch.js landPerson)
    if (p.personHeld && FW()?.landPerson) FW().landPerson();
    refresh(p);
    if (!p.humanBase) { p.humanBase = p.files; p.sinceAgent = p.resumedSince || p.lastV; p.sinceN = p.n; delete p.resumedSince; }
    startLooks(p);
    for (const f of p.held.splice(0)) f();
    publish(p);
  }
  // The attached pair looks at the code and the settings every 500 ms, or once a second while the tab is hidden,
  // because browsers run a hidden tab's timers no more often than that. A tab shown again looks at once (boot).
  // It also writes the state at least every ALIVE_MS while it holds the folder, any other write counting, so alive_at
  // tells an agent whose request waits a page that went quiet from a busy one. That heartbeat is no
  // publication (flush), so a quiet page keeps the agent's base.
  const ALIVE_MS = 15000;
  function startLooks(p) {
    clearInterval(p.timer);
    p.timer = setInterval(() => {
      if (P !== p) return;
      refresh(p); reportSettings(p);
      if (Date.now() - Math.max(p.writtenAt || 0, p.beatAt) >= ALIVE_MS) { p.beatAt = Date.now(); flush(p, true); }
    }, document.hidden ? 1000 : 500);
  }
  function detach() {
    pairing = null;                 // an attach still reading its state back stops there
    attachGen++;
    const p = P;
    if (!p) return;
    P = null;
    p.personHeld = null;              // only the restore it was kept for may land it
    p.sourceChanges = [];
    document.dispatchEvent(new CustomEvent("kscope:agent-source"));
    clearInterval(p.timer);
    clearTimeout(p.refreshTimer);
    p.queue = [];
    if (p.active) p.active.cancelled = true;
    p.active = null;
    p.lastBuild = null; // Build receipts belong to the active LiveEdit attachment.
    for (const id of p.order) {
      const R = p.requests[id];
      if (R && (R.state === "queued" || R.state === "running")) {
        refuseRest(R, "the page left the kernel");
        R.state = "stopped"; R.now = null;
      }
    }
    for (const w of p.waiters.slice()) w.resolve(null);
    p.waiters = [];
    // the last picture says so: an agent waiting on a request stops waiting (closing: a detached pair still writes,
    // once). A publish still pending, or one a late result makes, would write the old picture over the next pair's.
    if (p.pubTimer) { clearTimeout(p.pubTimer); p.pubTimer = 0; }
    p.closing = true;
    const done = () => { p.closing = false; };
    closing = closing.then(() => flush(p)).then(done, done);
  }

  function boot() {
    setInterval(() => { for (const p of sessions.values()) pruneVersions(p); }, 60000);
    for (const ev of ["pointerdown", "keydown"])
      window.addEventListener(ev, () => { usedAt = Date.now(); }, { capture: true, passive: true });
    document.addEventListener("kscope:result", (ev) => { onResult(ev.detail); });
    document.addEventListener("kscope:loop", (ev) => { onLoop(ev.detail); });
    // every setting the agent reads is in the state (settings), so any change is news
    if (window.KSettings) KSettings.onAny(() => { publish(P); });
    // ...and so is the person's SASS selection (human_selection), a rebuild's carry of it included
    document.addEventListener("kscope:sass-pick", () => { publish(P); });
    document.addEventListener("visibilitychange", () => {
      const p = P;
      if (!p || !p.timer) return;
      startLooks(p);
      if (!document.hidden) { refresh(p); reportSettings(p); }
    });
    if (window.SrcView) SrcView.onReady(() => {
      // FileWatch samples a synchronous disk batch as the agent's before this reads the final text.
      SrcView._editor().onDidChangeModelContent((e) => {
        if (P) P.undoing = !!(e && e.isUndoing);      // (refresh: an undo of the agent's change says so)
        scheduleRefresh(P);
      });
    });
    if (window.SrcView && SrcView.onReady) SrcView.onReady(wireFocus); else wireFocus();
  }

  window.PairLoop = {
    logic,
    attach, detach,
    isRequest: (text) => !parseGo(text).legacy,
    // a request this folder has not answered yet (its id unknown): it will run
    isNew: (text) => { const g = parseGo(text); return !!(P && g.req && g.req.id != null && !P.seen.has(g.req.id)); },
    request, admit,
    jump,
    // "agent" while an agent's request runs: the busy marks read it
    // FileWatch supplies one exact before/after pair for a go batch, including unbuilt human edits.
    noteSourceChange: (before, after) => {
      if (!P || P.refused || !before || !after || JSON.stringify(before) === JSON.stringify(after)) return;
      const last = P.sourceChanges[P.sourceChanges.length - 1];
      P.sourceChanges.push({ id: "go-" + (++P.sourceChangeSeq), before, after, previous: last?.after || null });
      if (P.sourceChanges.length > 50) P.sourceChanges.shift();
      document.dispatchEvent(new CustomEvent("kscope:agent-source"));
    },
    sourceChanges: () => P ? P.sourceChanges.slice() : [],
    // the `launch` keys the folder's state publishes for a kernel (docOf)
    launchCompare,
    actorNow: () => (agentNow(P) ? "agent" : null),
    // the agent's step is a build (requests[id].now), which the busy chip marks as the agent's (busy.js)
    agentBuild: () => !!(agentNow(P) && P.active.R.now && P.active.R.now.kind === "build"),
    // The person's edits could not be written back: one line per file, cleared when they are.
    setConflicts: (list) => {
      const p = P;
      if (!p) return;
      const next = (list || []).map(String);
      if (next.join("\n") === p.conflicts.join("\n")) return;
      p.conflicts = next;
      publish(p);
    },
    attached: () => !!P,
    // a folder's pair is reading its state back (attach): the watch's poll waits until it is attached
    attaching: () => !!pairing || (checking !== 0 && checking === attachGen),
    // moves on at every attach and detach: a poll that read across one lands nothing (filewatch.js tick)
    epoch: () => attachGen,
    // The watch is about to land disk text (filewatch.js onDiskText): who changed the code so far is read now, so the
    // person's typing since the last half-second look is never taken for part of the agent's change. sample("agent")
    // at a batch's end: what changed since its first look is the disk text it applied.
    sample: (by) => { if (P) refresh(P, by === "agent" ? "agent" : undefined); },
    // The popover's line: the folder's last write, or why it failed.
    // the code's content id the folder's state names (codeVersion), or null
    version: () => (P && P.lastV) || null,
    status: () => (P ? { writtenAt: P.writtenAt, error: P.error, startedAt: P.active?.startedAt, notice: P.notice, active: P.active ? P.active.id : null } : null),
    humanEdits: () => P ? { lines: changedLines(P.humanBase, P.files),
      files: Object.keys(P.files || {}).filter(f => P.files[f] !== P.humanBase?.[f]) } : null,
    lastSynced: (path) => P?.synced?.[fileName(path)],
    // The file's text as the last extra file names it (null: none yet), which is the only text the file watch writes
    // back, so the folder never holds typing that the extra file does not name.
    published: (path) => P && has(P.published, fileName(path)) ? P.published[fileName(path)] : null,
    writing: () => !!P?.publishing,
    wroteBack: (path, text, mod) => {
      if (!P) return;
      const f = fileName(path);
      P.wroteBack[f] = cyrb53(text) + "@" + mod; delete P.backHash[f];
    },
    // A folder text that is the page's own (its last write-back of the file, or the agent's view it read), this
    // session's or the reloaded page's, by text and modification time: an agent's save of the same text is newer.
    ownBack: (path, text, mod) => {
      if (!P) return false;
      const f = fileName(path), want = cyrb53(text) + "@" + mod;
      return has(P.wroteBack, f) ? P.wroteBack[f] === want : has(P.backHash, f) && P.backHash[f] === want;
    },
    // The person has edits the agent has not seen: typing on screen since the agent's base, or typing a reload holds
    // back. A folder's first read then never lands over the editor (filewatch.js onDiskText).
    unseen: () => !!P && ((P.personHeld && Object.keys(P.personHeld).length > 0) ||
      Object.keys(P.files || {}).some(f => P.files[f] !== P.humanBase?.[f])),
    // the file's text at the last publication while a reload holds back the person's edits the agent has not seen
    // (resumeFrom): the watch lands it rather than the folder's (filewatch.js onDiskText) until that file changes, a go
    // is admitted or the pair stops
    personText: (path) => P?.personHeld && has(P.personHeld, fileName(path)) ? P.personHeld[fileName(path)] : null,
    personDone: (path) => { if (P?.personHeld) delete P.personHeld[fileName(path)]; },
    // the file's text at the pair's last look (null: none yet)
    sampled: (path) => P?.files && has(P.files, fileName(path)) ? P.files[fileName(path)] : null,
    humanBase: (path) => P && has(P.files, fileName(path)) ? P.humanBase?.[fileName(path)] ?? "" : null,
    // The picture as the next write would hold it (tests); `refresh` reads the code first.
    state: () => { if (!P) return null; refresh(P); const d = docOf(P); P.seq--; return d; },
    flush: () => (P ? flush(P) : Promise.resolve()),
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
