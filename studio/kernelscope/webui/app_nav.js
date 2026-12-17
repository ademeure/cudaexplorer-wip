"use strict";
// Subject navigation: the kernel picker, breadcrumbs, the welcome view and the catalog's kernel list.

// For the New kernel dialog's live "taken" check (the serve re-checks under its build lock).
function catalogNames() {
  const out = new Set();
  ((LAST_INDEX && LAST_INDEX.kernels) || []).forEach(k => {
    if (k && typeof k.file === "string")
      out.add(k.file.replace(/\.json$/, ""));
  });
  ((SUBJECTS && SUBJECTS.scratch) || []).forEach(k => {
    if (k && typeof k.file === "string")
      out.add(k.file.replace(/\.json$/, ""));
  });
  return out;
}

function catalogCategories() {
  const s = new Set();
  ((SUBJECTS && SUBJECTS.projects) || []).forEach(p => {
    if (p && typeof p.category === "string" && p.category) s.add(p.category);
  });
  return [...s].sort((a, b) => _LABEL_COLLATOR.compare(a, b));
}

// The on-screen kernel's source as the editor holds it, plus the artifact whose build settings the copy takes.
function copySourceOfScreen() {
  if (!loadedFile || !window.LiveEdit || !LiveEdit.sourceBag) return null;
  const bag = LiveEdit.sourceBag();
  if (!bag) return null;
  // a share link on screen (share.js) is copied as its source alone: it is no kernel of this serve's to copy from
  const share = window.KShare && KShare.shown();
  if (share) return { name: null, label: share.name, bag, suggest: share.name, dirty: false };
  const name = String(loadedFile).replace(/\.json$/, "");
  const cur = window.KSubject ? KSubject.current() : {};
  const proj = cur.project && cur.project !== "scratch"
    ? ((SUBJECTS && SUBJECTS.projects) || []).find(p => p.id === cur.project)
    : null;
  const k = KINDEX[loadedFile] || {};
  const label = proj ? `${proj.name || proj.id} / ${cur.target}`
    : (k.kernel || name);
  return { name, label, bag,
           suggest: proj ? `${proj.id}_${cur.target}` : (k.kernel || name),
           dirty: !!(LiveEdit.isDirty && LiveEdit.isDirty()) };
}

// #pane=: show that pane (focus it on phones); a lazily registered pane is revealed when it registers.
let PENDING_PANE = null;
function lazyPaneWaits(id) {
  if (!document.querySelector('.pane[data-lazy-pane="' + String(id).replace(/["\\]/g, "") + '"]'))
    return false;
  const a = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
  return !(a && a.data && !(window.KImport && KImport.is && KImport.is(a.data)));
}
// `attend`: a user's door (a menu item), so a pane already on screen answers and a maximised other pane steps aside.
function revealPane(id, attend) {
  if (!window.Panes || !Panes.layout) return;
  if (!Panes.layout().panes.some(p => p.id === id)) {
    if (lazyPaneWaits(id)) { PENDING_PANE = id; return; }
    PENDING_PANE = null;
    _kernelHashWarn("pane-not-found", 0, null, null, id);
    return;
  }
  PENDING_PANE = null;
  if (document.body.classList.contains("ks-mobile")) { Panes.focusPane(id); return; }
  const L = Panes.layout(), was = L.panes.find(p => p.id === id);
  if (attend && L.focused && L.focused !== id) Panes.focusPane(null);
  Panes.setPaneVisible(id, true);
  if (attend && was && was.visible && Panes.flashPane) Panes.flashPane(id);
}
document.addEventListener("kscope:pane-registered", (e) => {
  const id = e && e.detail ? e.detail.id : null;
  if (id && id === PENDING_PANE) revealPane(id);
});
document.addEventListener("kscope:subject", (e) => {
  if (!PENDING_PANE || (e.detail && e.detail.phase === "prepare")) return;
  if (!Panes.layout().panes.some(p => p.id === PENDING_PANE)) revealPane(PENDING_PANE);
});

// The navigation funnel (KSubject.onNavigate); `kernel` and `version` bind when that artifact paints.
// Project opens may build before they know the artifact's name. Capture the click before any of those reads.
function beginSubjectNavigation() {
  cancelSubjectLoad();
  return KSubject.acceptHash(location.hash);
}

function navigateSubject(coords) {
  coords = coords || {};
  if (coords.kernel && !coords.project && !coords.target && !coords.file) {
    // A rebuild's whole artifact can answer this pick from its new data. A pending slice still needs cancelling.
    if (pendingReload(loadedFile) && !LOOK && !lookWant)
      return navigateSubject({ ...coords, file: loadedFile });
    // A function move within the loaded artifact; reselecting the current one supersedes a pending slice switch.
    cancelSubjectLoad();
    // the kernel that lives only in this page keeps the address it came with (a share link's #share=<id>): the link
    // on screen, not a second one still opening, which this pick cancels
    const inPage = !!window.KBrowserKernel && KBrowserKernel.active();
    if (inPage && window.KShare) KShare.keepAddress();
    KSubject.acceptHash(location.hash, inPage);
    _clearKernelHashWarn();
    if (loadedFile) $("kernel").value = loadedFile;
    const before = FUNC;
    const moved = requestFunc(coords.kernel);
    if (moved && before === coords.kernel) announceSubject();
    return moved;
  }
  let file = coords.file || null;
  if (!file) {
    const r = KSubject.fileForCoords(SUBJECTS, LAST_INDEX,
                                     coords.project, coords.target);
    if (!r.file) {
      if (subjectsPartialSince === null) return false;
      // Coordinates the boot's own rows cannot place (another project's target) are placed by the whole list. The
      // navigation is claimed now, as a project open claims it, so the load under way stops; it goes on only if no
      // navigation or explicit load came after it.
      const intent = beginSubjectNavigation(), asked = askedLoad;
      wholeSubjects.then(() => {
        if (KSubject.ownsNavigation(intent) && askedLoad === asked) navigateSubject(coords);
      });
      return true;
    }
    file = r.file;
  }
  const ksel = $("kernel");
  // A pane-only or equivalently encoded hash keeps its transfer. An accepted same-file intent can use the pending
  // bytes with its own extras. If those bytes already finished before this handler, the guard dropped them and
  // restored loadTarget, so this navigation starts a fresh transfer.
  if (!coords.fromHash || !KSubject.ownsNavigation(KSubject.navigation())) {
    const transfer = file === loadTarget && (loadedFile !== file || pendingReload(file)) && !coords.look && !lookWant
      ? KSubject.navigation() : null;
    if (!transfer) cancelSubjectLoad();
    KSubject.acceptHash(location.hash, coords.preserveHash, transfer);
  }
  _clearKernelHashWarn();
  ensureKernelOption(file);
  ksel.value = file;
  // The pick is saved when made, not when loaded, so a reload mid-load keeps it; the boot's own pick is not saved.
  const bootPick = !navSeen;
  navSeen = true;
  if (!bootPick && file !== loadTarget) rememberPick(file);
  // the hidden-count button follows now, not at the artifact's announce. The freshness notice's row comes with the
  // kernel it belongs to (announceSubject), in the frame its crumb draws, so a failed load keeps the shown kernel's;
  // only the boot's is painted now, so a stale kernel has its row in the first frame, before any pane is drawn
  syncHiddenKernelsBtn();
  if (bootPick) window.KFreshness?.paint(file);
  // A hash with no #k= means the target's default function (subject.js formatHash leaves it out for that one), so
  // an edited or older address of the kernel on screen moves to it; a load of another kernel opens it by itself.
  const defaultWanted = !!coords.fromHash && !coords.kernel;
  const wantFunc = coords.kernel || (defaultWanted && file === loadedFile ? defaultFuncNow() : null);
  // Look mode: a new looked state is a history entry unless the hash brought it. Leaving a look reloads the
  // working copy, so frozen DATA never stays labelled as working.
  const look = coords.look || null;
  const lookNow = lookWant && lookWant.file === file ? lookWant.vid : null;
  if (look || lookWant || LOOK) {
    // A hash without k into or out of a look means the default of the document it opens, not of the one on screen
    // (two versions may differ in their functions), so no function is kept and that document opens on its own.
    const keepFn = defaultWanted ? null : (wantFunc || (loadedFile === file ? FUNC : null));
    if (look && look === lookNow) {
      if (wantFunc && wantFunc !== FUNC) requestFunc(wantFunc);
      return true;
    }
    if (look) {
      if (!coords.fromHash && window.KSubject && KSubject.pushLook)
        KSubject.pushLook(file, keepFn, look);
      lookWant = { file, vid: look };
      loadTarget = file;
      startLook(file, look, keepFn);
      return true;
    }
    lookWant = null;
    lookTok++; lookFetching = false;                 // a look still loading is dropped
    if (!coords.fromHash && window.KSubject && KSubject.pushLook)
      KSubject.pushLook(file, keepFn, null);
    hashExtras = { file, func: keepFn, version: null, keep: true };
    loadKernel(file);
    return true;
  }
  // a build's first view does not know the default yet (noteDefaultFunc), so a hash without k waits for the whole view;
  // a pick already waiting is newer (a navigation of other coordinates cleared the slot in cancelSubjectLoad, so one
  // still here came after this address, and an owned change such as #pane= must not undo it)
  if (defaultWanted && file === loadedFile && !wantFunc && DATA && DATA.partial &&
      !(partialWant && partialWant.file === file)) partialWant = { file, fn: null };
  const extras = (wantFunc || coords.version)
    ? { file: file, func: wantFunc, version: coords.version || null } : null;
  // Reselecting the requested file loads nothing (docs/LIVE_LOOP.md "Reselect is a no-op"); a failed load retries.
  if (file === loadTarget && !(loadFailure && loadFailure.file === file)) {
    if (loadedFile === file && !pendingReload(file)) {
      // reselecting a slice reopens the size options, still without a load
      if (DATA && DATA.slice && DATA.slice.function)
        showMegaBanner(file, DATA.slice.total_bytes || 0);
      if (extras) applyHashExtras(extras);
      if (!coords.fromHash) announceSubject();
    }
    // In flight, the newest navigation owns the extras slot, even an extras-less one.
    else {
      hashExtras = extras;
      // A reload owns this choice across both its catalog and artifact waits, even after extras are consumed.
      if (pendingReload(file)) reloadPending.choice = extras;
    }
    return true;
  }
  hashExtras = extras;
  loadKernel(file);
  return true;
}

// One labelling rule (`#2` for a second instantiation) for the select, the crumb and the picker.
function fnRows(syms) {
  const labels = syms.map(fnLabel);
  const dup = {};
  labels.forEach(l => { dup[l] = (dup[l] || 0) + 1; });
  const seen = {};
  return syms.map((sym, i) => {
    let label = labels[i];
    if (dup[label] > 1) {
      seen[label] = (seen[label] || 0) + 1;
      label += ` #${seen[label]}`;
    }
    return { sym, label };
  });
}

// /api/subjects' rows by artifact file, built once per payload (loadSubjects and loadSubjectRows replace SUBJECTS whole,
// and nothing edits it in place): each catalog row's facts and tooltip found its row with a scan of every row, which made a picker fill
// and a crumb menu quadratic in the catalog.
let SUBJ_INDEX = null;   // {of: SUBJECTS, scratch: Map(file -> its first row), targets: Map(file -> {p, t}, the last)}
function subjIndex() {
  if (SUBJ_INDEX && SUBJ_INDEX.of === SUBJECTS) return SUBJ_INDEX;
  const scratch = new Map(), targets = new Map();
  ((SUBJECTS && SUBJECTS.scratch) || []).forEach(s => { if (s && !scratch.has(s.file)) scratch.set(s.file, s); });
  ((SUBJECTS && SUBJECTS.projects) || []).forEach(p =>
    (p.targets || []).forEach(t => { if (t.artifact_name) targets.set(t.artifact_name + ".json", { p, t }); }));
  return (SUBJ_INDEX = { of: SUBJECTS, scratch, targets });
}
const subjScratchRow = (file) => subjIndex().scratch.get(file);
// Versions by id, and each artifact's newest descriptor, for one pass over the catalog (withRowVersions): VINDEX
// changes in place between passes, so no index outlives one.
let ROW_VERSIONS = null;   // {byId: Map(id -> its first row), newest: Map(original_artifact -> its last row)}
const rowVersion = (vid) => ROW_VERSIONS ? ROW_VERSIONS.byId.get(vid)
  : ((VINDEX && VINDEX.versions) || []).find(v => v && v.id === vid);
// versions append oldest-first, so the last row naming the artifact is its newest
const newestVersionOf = (file) => ROW_VERSIONS ? ROW_VERSIONS.newest.get(file)
  : ((VINDEX && VINDEX.versions) || []).slice().reverse().find(
    v => v && (v.resources || {}).original_artifact === file);
function withRowVersions(fn) {
  if (ROW_VERSIONS) return fn();
  const byId = new Map(), newest = new Map();
  ((VINDEX && VINDEX.versions) || []).forEach(v => {
    if (!v) return;
    if (!byId.has(v.id)) byId.set(v.id, v);
    newest.set((v.resources || {}).original_artifact, v);
  });
  ROW_VERSIONS = { byId, newest };
  try { return fn(); } finally { ROW_VERSIONS = null; }
}

// A scratch row's functions from /api/subjects, else the vindex descriptor, else null.
function scratchFns(k) {
  const sub = subjScratchRow(k.file);
  // an authoritative answer, empty included, is final
  if (sub && Array.isArray(sub.functions)) return sub.functions;
  if (VINDEX) {
    const vid = (VINDEX.aliases || {})[k.file];
    // the alias's current snapshot first, else the newest descriptor
    const d = rowVersion(vid) || newestVersionOf(k.file);
    const fns = d && d.target && d.target.functions;
    if (Array.isArray(fns) && fns.length) return fns;
  }
  return null;
}

// Number.prototype.toLocaleString() builds a formatter per call, and every catalog row's facts call it on each
// subject change: one formatter gives the same text.
const NUM_FMT = new Intl.NumberFormat();
const localeNum = (x) => (typeof x === "number" ? NUM_FMT.format(x) : x.toLocaleString());

// A count in whole words ("1 function", "368 lines"), as the row hovers and the guide say them.
const countOf = (n, word) => localeNum(n) + " " + word + (Number(n) === 1 ? "" : "s");

// Only counts already in hand: never a fetch, never a guess.
function rowInfo(nFns, loc) {
  const parts = [];
  if (nFns != null && nFns > 0) parts.push(countOf(nFns, "function"));
  if (loc != null && loc > 0) parts.push(countOf(loc, "line"));
  return parts.join(" · ") || null;
}

function scratchLoc(k) {
  const sub = subjScratchRow(k.file);
  if (sub && typeof sub.source_lines === "number") return sub.source_lines;
  if (VINDEX) {
    const vid = (VINDEX.aliases || {})[k.file];
    const d = rowVersion(vid);
    const st = d && d.stats;
    if (st && typeof st.source_lines === "number") return st.source_lines;
  }
  return null;
}

// Row tooltips from /api/subjects facts: nothing here fetches, and an absent fact is an absent line.

const num = (n) => (n == null ? null : NUM_FMT.format(Number(n)));

function humanBytes(b) {
  if (b == null || !isFinite(b)) return null;
  if (b < 1024) return b + " B";
  const u = ["KB", "MB", "GB", "TB"];
  let v = b / 1024, i = 0;
  while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
  return (v >= 100 ? v.toFixed(0) : v.toFixed(1)) + " " + u[i];
}

function relAge(ns) {
  if (ns == null || !isFinite(ns)) return null;
  const s = Math.max(0, (Date.now() - Number(ns) / 1e6) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return Math.floor(s / 60) + "m ago";
  if (s < 86400) return Math.floor(s / 3600) + "h ago";
  return Math.floor(s / 86400) + "d ago";
}

function tipBlock(head, facts, doc) {
  const lines = [head];
  const f = (facts || []).filter(Boolean).join(" · ");
  if (f) lines.push(f);
  if (doc) lines.push("", String(doc));
  return lines.join("\n");
}

function subjTargetByFile() { return subjIndex().targets; }

function projMeta(p) {
  if (!p) return "";
  return [p.n_targets != null ? countOf(p.n_targets, "target") : null,
          p.source_lines ? countOf(p.source_lines, "line") : null,
          p.arch || null].filter(Boolean).join(" · ");
}

function tgtMeta(t) {
  if (!t) return "";
  return [t.n_kernels ? countOf(t.n_kernels, "function") : null,
          t.main_lines ? countOf(t.main_lines, "line") : null,
          t.arch || null,
          t.status === "unbuilt" ? "unbuilt" : null].filter(Boolean)
    .join(" · ");
}

function scratchMeta(k) {
  if (!k) return "";
  const sub = subjScratchRow(k.file) || {};
  const loc = scratchLoc(k);
  return [markWord(k),
          sub.n_functions ? countOf(sub.n_functions, "function") : null,
          loc ? countOf(loc, "line") : null,
          k.arch || null].filter(Boolean).join(" · ");
}

function projectTip(p) {
  if (!p) return "";
  return tipBlock(`${p.name || p.id} — project`, [
    p.n_targets != null
      ? `${num(p.n_targets)} target${p.n_targets === 1 ? "" : "s"}` +
        (p.n_built != null ? ` (${num(p.n_built)} built)` : "")
      : null,
    p.n_files != null ? `${num(p.n_files)} files` : null,
    p.source_lines ? `${num(p.source_lines)} lines` : null,
    p.arch || null,
    relAge(p.updated_ns) ? "updated " + relAge(p.updated_ns) : null,
    p.category ? "category: " + p.category : null,
    p.archived ? "archived" : null,
  ], p.notes);
}

function targetTip(p, t) {
  if (!t) return "";
  const head = `${(p && (p.name || p.id)) || "?"} ▸ ${t.id}` +
    (t.status ? ` — ${t.status === "stale" && markWord({ file: t.artifact_name + ".json" }) || t.status}` : "");
  return tipBlock(head, [
    t.main ? "main: " + t.main : null,
    t.main_lines ? `${num(t.main_lines)} lines` : null,
    t.n_kernels != null
      ? `${num(t.n_kernels)} kernel${t.n_kernels === 1 ? "" : "s"}` : null,
    t.arch || null,
    humanBytes(t.bytes) ? "artifact " + humanBytes(t.bytes) : null,
  ], t.doc);
}

function scratchTip(k, rowShowsArch) {
  if (!k) return "";
  const sub = subjScratchRow(k.file) || {};
  // Every row that wears this tip already shows the kernel's name, functions and lines (the crumb menu's its
  // architecture too): it adds the rest.
  const facts = [
    rowShowsArch ? null : k.arch || null,
    k.verbatim ? 'verbatim (verify "off"): the source as written, statement lines'
      : k.quick ? 'quick split (verify "quick"): the source as written, rows placed by one split compile'
      : k.stmts_transformed != null ? `${num(k.stmts_transformed)} split statements` : null,
    k.variant ? `variant of ${k.base}` : null,
    kernelHidden(k) ? "tagged probe/smoke" : null,
    humanBytes(sub.bytes) ? "artifact " + humanBytes(sub.bytes) : null,
    markWord(k) ? `${markWord(k)}: ${markTip(k)}` : null,
  ].filter(Boolean).join(" · ");
  return [facts, sub.doc ? String(sub.doc) : ""].filter(Boolean).join("\n\n");
}

function catalogTip(k) {
  if (!k || !k.file) return "";
  const hit = subjTargetByFile().get(k.file);
  return hit ? targetTip(hit.p, hit.t) : scratchTip(k);
}

function funcTip(sym, label) {
  const meta = ((DATA && DATA.slice && DATA.slice.functions_meta) || {})[sym]
    || {};
  const insns = meta.insns != null ? meta.insns
    : ((DATA && functionSection(sym) || {}).split_insns || [])
        .length || null;
  const lines = [sym];
  if (label && label !== sym) lines.push(label);
  if (insns) lines.push(`${num(insns)} SASS instructions`);
  return lines.join("\n");
}

// The breadcrumb's, picker's and command palette's lists (levels target | function | version | tree); app.js owns the
// catalog and labels. Unordered lists (projects, scratch) sort by label; a project's lists keep their order.
const _LABEL_COLLATOR = new Intl.Collator(undefined,
  { numeric: true, sensitivity: "base" });
function byLabel(a, b) {
  return _LABEL_COLLATOR.compare(String((a && a.label) || ""),
                                 String((b && b.label) || ""));
}

function kernelsByLabel(rows) {
  const lbl = (k) => String(k.label != null ? k.label : (k.kernel || k.file));
  return rows.slice().sort((x, y) => _LABEL_COLLATOR.compare(lbl(x), lbl(y)));
}

function claimedFiles() { return new Set(subjIndex().targets.keys()); }

// Without /api/subjects the page can neither archive nor delete. A share link is offered where the serve makes them,
// which only its status says (KShare.on).
const scratchActs = (archived, restore) => SUBJECTS
  ? [archived ? "unarchive" : "archive", ...(restore ? ["restore-original"] : []),
     ...(window.KShare && KShare.on() ? ["share"] : []), "delete"] : null;
// The picker can paint its rows before the first status lands, since the boot that opens on its own kernel's rows
// (bootSubjects) shows the page sooner. So when a status changes that answer, an open picker paints again (once any
// row menu open in it has closed), and the kernel menu offers "Share public link…" without a reopen.
let shareOffered = false;
if (window.Panes && Panes.onStatus) Panes.onStatus(() => {
  const on = !!(window.KShare && KShare.on());
  if (on === shareOffered) return;
  shareOffered = on;
  if (window.Picker && Picker.refreshWhenIdle) Picker.refreshWhenIdle();
});
// A kernel's "B200 only" mark follows the GPU catalog (staleness.js elsewhere), which can land after the menus are
// drawn: they are drawn again from the list the page holds, with no read (a refreshIndex here reread the subjects, and a
// failed read emptied them). The native select waits until it loses focus, so a choice under way is not redrawn, and
// it redraws once however many changes came meanwhile.
let gpuMarksOnBlur = false;
document.addEventListener("kscope:gpu-marks", () => {
  const sel = $("kernel");
  const redraw = () => { gpuMarksOnBlur = false; if (LAST_INDEX) fillKernelSel(LAST_INDEX); };
  if (sel && document.activeElement === sel) {
    if (!gpuMarksOnBlur) sel.addEventListener("blur", redraw, { once: true });
    gpuMarksOnBlur = true;
  } else redraw();
  if (window.Picker && Picker.refreshWhenIdle) Picker.refreshWhenIdle();
});
const projectActs = (p) => SUBJECTS
  ? ["category", p.archived ? "project-unarchive" : "project-archive",
     "project-delete"] : null;

function crumbChoices(level, cur) { return withRowVersions(() => crumbChoicesPass(level, cur)); }
function crumbChoicesPass(level, cur) {
  const projects = (SUBJECTS && SUBJECTS.projects) || [];
  const entries = listedKernels((LAST_INDEX && LAST_INDEX.kernels) || []).filter((k) => subjectsName(k.file));
  // the kernels no project claims and the scratch rows, built for the levels that list them (the crumb asks for every
  // level on each subject change)
  let sc = null;
  const scratchOf = () => {
    if (sc) return sc;
    const claimed = claimedFiles();
    // An agent's copy is reached through its target's History, never as a peer kernel; "show hidden" lists them.
    const unclaimed = entries.filter(k => !claimed.has(k.file) &&
      (showHiddenKernels() || !kernelHidden(k) || k.file === loadedFile) &&
      (!agentCopyOf(k.file) || showHiddenKernels() || k.file === loadedFile));
    const rows = kernelsByLabel(unclaimed.filter(k => !kernelArchived(k) || k.file === loadedFile));
    return (sc = { unclaimed, rows });
  };
  if (level === "target") {
    if (cur.project && cur.project !== "scratch") {
      const p = projects.find(x => x.id === cur.project);
      return ((p && p.targets) || []).filter(KSubject.targetLoadable).map(t => {
        const word = markWord({ file: t.artifact_name + ".json" });
        return { label: t.id + (word ? ` (${word})` : ""),
          coords: { project: cur.project, target: t.id },
          head: t.group || "",
          meta: tgtMeta(t), title: targetTip(p, t),
          current: cur.target === t.id };
      });
    }
    return scratchOf().rows.map(k => ({
      label: agentCopyOf(k.file) ? agentCopyOf(k.file).label
        : k.label != null ? k.label : (k.kernel || k.file),
      coords: { project: "scratch",
                target: String(k.file).replace(/\.json$/, "") },
      meta: scratchMeta(k), title: scratchTip(k, true),
      current: loadedFile === k.file })).sort(byLabel);
  }
  if (level === "function") {
    // artifactFuncs, not the resident keys: a slice's menu still offers every function
    return fnRows(artifactFuncs()).map(f => ({
      label: f.label, title: funcTip(f.sym, f.label),
      coords: { kernel: f.sym },
      current: FUNC === f.sym }));
  }
  // Snapshots off the vindex projection, newest first; empty keeps the version chip disabled.
  if (level === "version") {
    if (!VINDEX || !cur.file) return [];
    // Descriptors keep their first original_artifact, so a deduplicated snapshot is reachable only
    // through the aliases map. The working version is the alias's, also in look mode.
    const wvid = (VINDEX.aliases || {})[cur.file] || null;
    const cvid = cur.version || wvid;
    // Which row is working, and since when: a build of an old version's code keeps that version's row and created_at
    // (the 02-06 lesson read "v1 · 7h ago" beside a "latest" the agent had built past). A newer one says so.
    const wstate = shownState(cur.file) || trueWorking(cur.file);
    const mine = VINDEX.versions.filter(v => v && ((v.resources &&
      v.resources.original_artifact === cur.file) || v.id === cvid || v.id === wvid || v.id === wstate));
    // With a SASS patch stack applied, the alias's version is only the stack's base, never "current".
    const patched = ACTIVE_SASS_TARGET > 0;
    // A row opens its version read-only; the working version's row is the working copy itself.
    const looking = LOOK ? LOOK.vid : null;
    // A working copy rebuilt from an older state's source says so: its machine code is today's.
    const rb = REBUILT[cur.file] || null;
    const rbOf = (v) => (rb && rb.state === v.id && rb.from ? rb.from : null);
    const nw = newerState(cur.file);
    const rel = (iso) => (window.Breadcrumb && Breadcrumb.relTime ? Breadcrumb.relTime(iso) : "");
    const ws = wstate ? stateSince(cur.file, wstate) : null;
    const since = ws && window.KStateBar && KStateBar.sinceWords
      ? KStateBar.sinceWords(versionDesc(wstate), ws, rel) : "";
    const stem = String(cur.file).replace(/\.json$/, "");
    // newest first by when each was last made: the working row by its last build, the others as made
    const made = (v) => (v.id === wstate && since ? ws.t : isoSec(v.created_at)) || 0;
    const nth = new Map(mine.map((v, i) => [v.id, i + 1]));
    const meta = (v) => [v.id === wstate ? "working" : nw && nw.vid === v.id ? "newer" : "",
      v.id === wstate ? since : "",
      window.Breadcrumb && Breadcrumb.versionMeta
        ? Breadcrumb.versionMeta(v.id === wstate && since ? Object.assign({}, v, { created_at: null }) : v)
        : ""].filter(Boolean).join(" · ");
    const rows = mine.slice().reverse().sort((x, y) => made(y) - made(x)).map((v) => ({
      // by order made: v1 is the first (a rebuild of its code keeps its number)
      face: "v" + nth.get(v.id),
      // a plain build's label is the kernel's own name: it says nothing here
      label: shortVid(v.id) + (v.label && v.label !== stem ? " · " + v.label : "") +
        (patched && cvid === v.id
          ? ` · base of the active patch stack (p${ACTIVE_SASS_TARGET})` : "") +
        (rbOf(v) ? " · rebuilt from " + shortVid(rbOf(v)) + "'s source" : ""),
      meta: meta(v),
      title: v.id + (v.label ? " · " + v.label : "") + (rbOf(v) ? " · rebuilt from " +
        rbOf(v) + "'s source with today's toolchain (its machine code differs from that state's)" : "") +
        (v.id === wstate && since ? " · first built " + rel(v.created_at) : ""),
      act: "preview",
      actTitle: "Read-only diff of this version against the current source",
      vid: v.id,
      // the working row is the one the steps menu marks (AppLive.workingState), and it opens the working copy
      coords: { project: cur.project, target: cur.target, kernel: cur.kernel,
                look: v.id === wstate ? null : v.id },
      current: looking ? v.id === looking : v.id === wstate }));
    // Which row is working is not known yet: the crumb waits for it rather than say "2 saved" for a moment.
    if (!looking && !wstate && workingPending(cur.file)) rows.settling = true;
    return rows;
  }
  // The picker's whole grouped catalog: each project's targets with their index variants (display only), then
  // scratch, tutorials and the archived groups.
  if (level === "tree") {
    const unclaimed = scratchOf().unclaimed;
    const byFile = new Map(entries.map(k => [k.file, k]));
    const rode = new Set();
    // the kernel's first version and its last own change (serve/subjects.py _date_rows), absent when unknown
    const dates = (o) => ({ created_ns: o ? o.created_ns : undefined, modified_ns: o ? o.modified_ns : undefined });
    const scratchRow = (k) => {
      const fns = scratchFns(k);
      const name = String(k.file).replace(/\.json$/, "");
      return { ...dates(subjScratchRow(k.file) || k),
        label: k.label != null ? k.label : (k.kernel || k.file),
        name,
        coords: { project: "scratch", target: name },
        fns: fns ? fnRows(fns) : [],
        info: rowInfo(fns ? fns.length : null, scratchLoc(k)),
        title: scratchTip(k),
        badge: window.KFreshness?.badge(k.file),
        acts: scratchActs(kernelArchived(k), window.KFreshness?.canRestore(k.file)),
        current: loadedFile === k.file };
    };
    const liveScratch = unclaimed.filter(k => !kernelArchived(k));
    const groups = [];
    projects.slice().sort((a, b) => _LABEL_COLLATOR.compare(
      String(a.name || a.id), String(b.name || b.id))).forEach(p => {
      const rows = [];
      (p.targets || []).filter(KSubject.targetLoadable).forEach(t => {
        // the target's entry catalog rides in /api/subjects, so function search is free
        const fns = (t.kernels || []).filter(e => e && e.symbol).map(e => ({
          sym: e.symbol,
          label: e.demangled || e.qualified_name || e.symbol }));
        rows.push({
          label: t.id,
          badge: window.KFreshness?.badge(t.artifact_name + ".json"),
          coords: { project: p.id, target: t.id },
          group: t.group || "",
          fns,
          info: rowInfo(fns.length, t.main_lines),
          title: targetTip(p, t), ...dates(t),
          current: cur.project === p.id && cur.target === t.id });
        const tk = (byFile.get(t.artifact_name + ".json") || {}).kernel;
        if (tk) liveScratch.forEach(k => {
          if (k.variant && k.base === tk && !rode.has(k.file)) {
            rode.add(k.file);
            rows.push(Object.assign(scratchRow(k), { label: "└ " + k.variant + " variant", child: true }));
          }
        });
      });
      // A project with nothing built still gets its header: its ⋯ is the only place to manage it here.
      groups.push({ kind: "project", pid: p.id,
                    label: p.name || p.id, rows,
                    info: rows.length ? projMeta(p)
                      : [projMeta(p), "nothing built"].filter(Boolean)
                        .join(" · "),
                    title: projectTip(p), ...dates(p),
                    category: p.category || "",
                    archived: p.archived === true,
                    acts: projectActs(p) });
    });
    // An index variant rides under its live base row, otherwise it stays a peer.
    const free = kernelsByLabel(liveScratch.filter(k => !rode.has(k.file)));
    const baseNameOf = (k) => k.variant && k.base ? String(k.base) : null;
    const byKernel = new Map(free.map(k => [k.kernel, k]));
    const kidsOf = new Map(), tops = [];
    free.forEach(k => {
      const b = baseNameOf(k);
      const p = b && b !== k.kernel ? byKernel.get(b) : null;
      if (p && !baseNameOf(p)) {
        if (!kidsOf.has(p.file)) kidsOf.set(p.file, []);
        kidsOf.get(p.file).push(k);
      } else tops.push(k);
    });
    const withKids = (k, row) => [row].concat((kidsOf.get(k.file) || []).map(c =>
      Object.assign(scratchRow(c), { label: "└ " + c.variant + " variant", child: true })));
    // A group's count names its rows: the variants under their base are rows too, so they are counted apart.
    const nKids = (ks) => ks.reduce((n, k) => n + (kidsOf.get(k.file) || []).length, 0);
    const nKernels = (n, kids) => `${n} kernel${n === 1 ? "" : "s"}` +
      (kids ? ` · ${kids} variant${kids === 1 ? "" : "s"}` : "");
    const tuts = tops.filter(k => tutorialOf(k)).sort((a, b) =>
      tutorialOf(a).order - tutorialOf(b).order);
    if (tuts.length)
      groups.push({ kind: "tutorial", label: "Tutorials",
                    rows: tuts.flatMap(k => {
                      const t = tutorialOf(k), row = scratchRow(k);
                      const label = `Tutorial ${t.order} of ${t.of}` +
                                    (t.title ? " - " + t.title : "");
                      return withKids(k, Object.assign(row, {
                        label,
                        badge: row.badge || (t.not_recorded
                          ? { text: NOT_RECORDED_BADGE, title: t.not_recorded, kind: "norec" }
                          : null),
                        tutorial: t,
                        info: [k.kernel || row.name, row.info]
                          .filter(Boolean).join(" · ") }));
                    }),
                    info: nKernels(tuts.length, nKids(tuts)),
                    title: "The tutorial kernels, in reading order. " +
                           "Each source contains its walkthrough.",
                    help: true });
    const tutFiles = new Set(tuts.map(k => k.file));
    const rest = tops.filter(k => !tutFiles.has(k.file));
    if (rest.length)
      groups.push({ kind: "scratch", label: KSubject.DEFAULT_PROJECT,
                    rows: rest.flatMap(k => withKids(k, scratchRow(k))),
                    info: nKernels(rest.length, nKids(rest)),
                    title: "default project — every artifact no project claims\n" +
                      "one-off builds, probes and study renderings",
                    help: true });
    const archived = kernelsByLabel(unclaimed.filter(k => kernelArchived(k)));
    if (archived.length)
      groups.push({ kind: "scratch", label: KSubject.DEFAULT_PROJECT, archived: true,
                    rows: archived.map(scratchRow),
                    info: nKernels(archived.length),
                    title: "archived kernels of the default project — ⋯ restores one",
                    help: true });
    return groups;
  }
  return [];
}

function showKernelWelcome(error) {
  if (window.KSubject && KSubject.setNone) KSubject.setNone(true);
  const notes = $("srcNotes");
  // New kernel leads where kernels can be made: a fresh install's first move is a template.
  const newBtn = !error && !!(window.KCatalog && KCatalog.newKernel);
  notes.innerHTML = `<section class="ks-welcome">
    <h3>${error ? "Could not load your kernels" : "Start with a CUDA kernel"}</h3>
    ${error ? "<p>Check the server connection, then reload to try again.</p>"
      // five or six words on the face, the rest in its tip (the rule for text a person reads)
      : '<p title="Start a kernel from a template, or open a project with your own CUDA source, then build it to see its SASS beside it.">From a template or your project.</p>'}
    <div class="ks-welcome-actions">${newBtn ? /* not a wait: an action label, input hint or layout measurement. */ '<button type="button" class="ed-btn ed-go" id="ksNewKernel">New kernel…</button>' : ""}
    <button type="button" class="ed-btn${newBtn ? "" : " ed-go"}" id="ksStartProject">Open projects</button>
    ${error ? '<button type="button" class="ed-btn" id="ksRetryCatalog">Reload</button>' : ''}
    <a href="guide.html">Quickstart guide →</a></div>
  </section>`;
  // The keyboard follows: the pane's first step, its project list, or New project where no project exists to list.
  $("ksStartProject").onclick = () => {
    Panes.focusPane("proj");
    [$("projSel"), $("projNew"), $("projRefresh")].find((e) => e && e.checkVisibility())?.focus({ preventScroll: true });
  };
  if (newBtn) $("ksNewKernel").onclick = () => KCatalog.newKernel();
  const retry = $("ksRetryCatalog");
  if (retry) retry.onclick = () => location.reload();
  // The welcome card lives in the Source pane, which a saved layout may keep closed, so the failure is said aloud too.
  if (error && window.KStateBar && KStateBar.toast)
    KStateBar.toast("Could not load your kernels. Check the server connection, then reload.", { kind: "bad" });
}

// GET /api/subjects names project targets that index.json hashes; null when its read failed.
let SUBJECTS = null;
// A first visit opens the serve's start kernel (the starting kernels' default, demos/starting/starting_kernels.toml),
// else the tutorial kernel (docs/TUTORIAL_KERNELS.md) when present, else complex_math.
const WELCOME_KERNEL = "complex_math";
const WELCOME_FIRST = "inline_sass_tour";
// The newest matching row (or its `_x` copy), never a reference twin; null lets the caller fall back. `start` is
// the serve's start kernel (/api/subjects start_kernel).
function welcomeKernelPick(kernels, start) {
  const stemOf = (k) => String(k.file || "").replace(/\.json$/, "");
  const named = (base) => (typeof base === "string" && base ? kernels.filter((k) => {
    const stem = stemOf(k);
    return stem === base || (stem.startsWith(base + "_") && !/__ref(_|$)/.test(stem));
  }).pop() || null : null);
  return named(start) || named(WELCOME_FIRST) || named(WELCOME_KERNEL);
}
// A new person's page can open before their serve has built the first starting kernel (/api/subjects says
// starting_pending), and its boot reads may race the install's end: after a boot that opened nothing, this looks
// again, and while the install runs it says so and opens the start kernel once it is listed, unless the person has
// opened one meanwhile. A failed read is asked again; as long as the install may wait for its turn. A loaded studio
// answers slowly or not at all for a while (a new person's serve still starting, a gateway that waited too long), so
// only reads that have all failed for STARTING_SILENT_MS end the wait. Then, or when the install ended with nothing
// to open and said why (starting_failed), the Welcome says so in plain words (startingTrouble).
const STARTING_SILENT_MS = 3 * 60 * 1000, FAST_TRIES = 20;
async function awaitStartingKernel() {
  const hold = () => !!(loadedFile || loadTarget);
  const pending = () => !!(SUBJECTS && SUBJECTS.starting_pending);
  const say = () => {
    // queued: the studio is still making the starting kernels' bake for this release, which this person's serve then
    // copies in (serve/starting_bake.py); else the copy runs, which takes about a second
    const queued = !!(SUBJECTS && SUBJECTS.starting_queued);
    const p = document.querySelector("#srcNotes .ks-welcome p");
    if (p) p.textContent = queued
      ? "The studio prepares the starting kernels once after each update, for everyone who joins. Yours open here "
        + "as soon as that is done."
      : "Your starting kernels are being copied into your workspace. The first one opens here when it is ready.";
  };
  if (pending()) say();
  let heard = Date.now(), why = "";        // the last read that answered, and why the wait ended without a kernel
  // as long as a bake may take (serve/starting_bake.py:BAKE_TIMEOUT_S, 30 min) and a little more
  const until = Date.now() + 32 * 60 * 1000;
  for (let i = 0; Date.now() < until; i++) {
    // half a second apart for the first 10 s, when a bake that stands has the copy done in about a second, so the start
    // kernel opens as soon as it is in rather than up to 2 s later; then 2 s, and 5 s after the first two minutes
    if (i) await new Promise((r) => setTimeout(r, i < FAST_TRIES ? 500 : i < 60 ? 2000 : 5000));
    // a visitor's preview has no install to wait for, so it lists nothing again (its status may say so late)
    if (Panes.preview()) break;
    if (hold()) return;
    let idx = null;
    const asked = Date.now();
    try {
      Panes.readChanged("subjects");
      await loadSubjects();
    } catch (e) { /* asked again below */ }
    try {
      const it = await Panes.httpJson("data/index.json", { cache: "no-store" });
      if (it.parsed && it.json && Array.isArray(it.json.kernels)) {
        idx = it.json;
        fillKernelSel(idx);
        if (window.Picker && Picker.refresh) Picker.refresh();
      }
    } catch (e) { /* asked again below */ }
    if (hold()) return;
    // either read that answered in this pass says the studio is there, and a list held from before says nothing
    //; a kernel is chosen only from both
    if (subjectsHeardAt >= asked || idx) heard = Date.now();
    if (!SUBJECTS || !idx) {
      // a failed read (SUBJECTS null, or no index) says nothing: the install may still be running
      if (Date.now() - heard < STARTING_SILENT_MS) continue;
      why = "silent";
      break;
    }
    const listed = listedKernels(idx.kernels);
    // while the install runs, only a kernel whose every step has ended (starting_done): its first step lists
    // the bare build, before its inline SASS and plans
    const done = new Set(Array.isArray(SUBJECTS.starting_done) ? SUBJECTS.starting_done : []);
    const ready = pending() ? listed.filter((k) => done.has(String(k.file || "").replace(/\.json$/, ""))) : listed;
    const pick = welcomeKernelPick(ready, SUBJECTS.start_kernel) || (pending() ? null : listed[0]);
    if (pick) {
      // The link's kernel, when this list names it now, with the link's function, version and look; one listed but
      // still being installed is waited for. Else the start kernel, which a lone #k= binds to as the boot binds it
      // (app.js navigateBoot), so it says when it has no such function.
      const hr = subjectFromHash(), named = hr.status === "ok" && !!hr.file;
      const linked = named && ready.some((k) => k.file === hr.file);
      if (named && !linked && pending() && listed.some((k) => k.file === hr.file)) continue;
      if (window.KSubject)
        KSubject.navigate(linked ? { file: hr.file, kernel: hr.func || null, version: hr.version || null,
                                     look: hr.look || null, fromHash: true }
                          : { file: pick.file, kernel: hr.status === "none" ? hr.func || null : null });
      keepListing();
      return;
    }
    if (!pending()) {
      if (SUBJECTS.starting_failed && Object.keys(SUBJECTS.starting_failed).length) why = "failed";
      break;
    }
    say();
  }
  if (hold()) return;
  if (!why && Date.now() >= until) why = "long";
  showKernelWelcome(false);
  if (why) startingTrouble(why);
}
// The Welcome's words when the starting kernels did not open: the install failed ("failed"), the studio did not answer
// for STARTING_SILENT_MS ("silent"), or the install still ran when the wait ended ("long"). In the last two the
// kernels may still be on their way.
const STARTING_TROUBLE = {
  failed: "Your starting kernels could not be built. Start a kernel of "
    + "your own here, or reload the page later to look again.",
  silent: "The studio did not answer for a few minutes, so your starting kernels may "
    + "still be on their way. Reload the page in a minute to look again.",
  long: "Your starting kernels were still being built after half an hour. "
    + "Reload the page later to look again, or start a kernel of your own here.",
};
function startingTrouble(why) {
  const p = document.querySelector("#srcNotes .ks-welcome p");
  if (p) p.textContent = STARTING_TROUBLE[why];
}
// After the first starting kernel opens, the picker keeps listing until the install ends, so it paints every kernel
// the import laid (serve/starting_bake.py:take lays them all at once): as long as a bake may take
// (serve/starting_bake.py:BAKE_TIMEOUT_S, 30 min) and a little more, every 3 s, or every 10 s while the install
// waits for the bake, and for 10 minutes more from when it leaves that wait. It stops after 10 failed reads in a row.
// The boot starts it once: its navigation does (app.js navigateBoot), or the whole subjects list it opened ahead of
// does (wholeListLanded), whichever says first that starting kernels are pending.
let listingKept = false;
function keepListingOnce() {
  if (!listingKept) { listingKept = true; keepListing(); }
}
async function keepListing() {
  let misses = 0;
  // the list on screen now, so a poll that finds nothing new repaints nothing
  let seen = ((LAST_INDEX && LAST_INDEX.kernels) || []).map((k) => k.file).sort().join("\n"), painted = false;
  let until = Date.now() + 32 * 60 * 1000, queued = false;
  while (Date.now() < until && misses < 10) {
    await new Promise((r) => setTimeout(r, queued ? 10000 : 3000));
    if (Panes.preview()) return;         // (as awaitStartingKernel)
    painted = false;
    try {
      Panes.readChanged("subjects");
      await loadSubjects();
      const it = await Panes.httpJson("data/index.json", { cache: "no-store" });
      if (it.parsed && it.json && Array.isArray(it.json.kernels)) {
        misses = 0;
        // repaint only when a kernel landed: a repaint closes an open picker menu
        const now = it.json.kernels.map((k) => k.file).sort().join("\n");
        if (now !== seen) {
          seen = now;
          painted = true;
          fillKernelSel(it.json);
          if (window.Picker && Picker.refresh) Picker.refresh();
        }
      } else misses++;
    } catch (e) { misses++; }
    const nowQueued = !!(SUBJECTS && SUBJECTS.starting_queued);
    if (queued && !nowQueued) until = Math.max(until, Date.now() + 10 * 60 * 1000);
    queued = nowQueued;
    if (SUBJECTS && !SUBJECTS.starting_pending) {
      if (painted) return;
      // a kernel's later steps change its row, not the list: paint the finished rows once
      const it = await Panes.httpJson("data/index.json", { cache: "no-store" }).catch(() => null);
      if (it && it.parsed && it.json && Array.isArray(it.json.kernels)) {
        fillKernelSel(it.json);
        if (window.Picker && Picker.refresh) Picker.refresh();
      }
      return;
    }
  }
}
// A new person's very first open points at the header's target menu, the way to pick the other demos: its text is
// red until they click it. The serve keeps the hint per person (first_open.py): this page
// session claims it once a kernel is on screen, so a reload of this page stays red and any other page, device or
// later open is never red, and the first click on the menu ends it for good. A phone, whose header has no target
// menu, and an automated browser the Welcome leaves alone, leave it for the person's first open that can show it.
// The colour lands with the subjects list, before the menu's first named face, so it never flickers; except when the
// boot opened with its own kernel's rows (a link or a saved pick, bootSubjects), which carry no hint: then it lands a
// moment after the face, with the whole list.
const FIRST_OPEN_SESSION = "ks:first-open:session";
// this tab's note of a click the serve has not heard yet (noteClicked)
const FIRST_OPEN_CLICKED = "ks:first-open:targets-clicked";
let TARGETS_HINT = false, targetsClick = null;
const firstOpenTabs = (() => { try { return new BroadcastChannel("ks-first-open"); } catch (e) { return null; } })();
// the Welcome waits for the first subjects list, so its target tip paints in its final colour (welcome.js start)
let subjectsKnown = null;
window.KSubjectsKnown = new Promise((res) => { subjectsKnown = res; });
// a hint's write, tried again a few times: a lost click would leave the hint open for a reload of this page
// A claim or a click is a write, so it waits for the status, and a visitor's preview (which may say so in its status
// alone) sends none: null.
async function firstOpenPost(body, tries = 3) {
  await Panes.probeStatus();
  if (Panes.preview()) return null;
  return Promise.resolve(Panes.httpPost("api/first_open", body)).then((t) => {
    if (t && t.ok) return t;
    if (tries <= 1) return t;
    return new Promise((res) => setTimeout(res, 1000)).then(() => firstOpenPost(body, tries - 1));
  });
}
function firstOpenSession() {
  try {
    let id = sessionStorage.getItem(FIRST_OPEN_SESSION);
    if (!id) {
      id = Array.from(crypto.getRandomValues(new Uint8Array(12)), (b) => b.toString(16).padStart(2, "0")).join("");
      sessionStorage.setItem(FIRST_OPEN_SESSION, id);
    }
    return id;
  } catch (e) { return null; }      // no session storage: no hint rather than one that shows on every open
}
// a click the serve has not heard yet, noted for this tab until it has, so a reload neither turns red nor loses it;
// the note goes once the serve answers, so a later person in this tab is not taken for one who clicked
function noteClicked(on) {
  try { if (on) sessionStorage.setItem(FIRST_OPEN_CLICKED, "1"); else sessionStorage.removeItem(FIRST_OPEN_CLICKED); } catch (e) { /* none */ }
}
function postClicked() {
  noteClicked(true);
  return firstOpenPost({ clicked: "targets" }).then((t) => { if (t && t.ok) noteClicked(false); }).catch(() => { /* noted */ });
}
// the hint ends on this page: the menu turns normal and a later click posts nothing
function dropTargetsHint() {
  document.body.classList.remove("ks-targets-hint");
  if (targetsClick) { document.removeEventListener("click", targetsClick, true); targetsClick = null; }
}
function targetsHint(subjects) {
  const hints = subjects && subjects.first_open_hints;
  const open = !!(hints && typeof hints === "object" && "targets" in hints);
  const me = firstOpenSession();
  const drop = dropTargetsHint;
  // a later list that no longer offers it to this session (clicked elsewhere, or claimed by another page): normal
  // a list with no open hint: a click this tab noted was heard after all, so the note goes (a list that failed to
  // load, null, says nothing about it)
  if (subjects && !open) noteClicked(false);
  if (TARGETS_HINT) { if (subjects && (!open || (hints.targets && hints.targets !== me))) drop(); return; }
  // a visitor's preview claims no hint: the claim and the click are writes (first_open.py)
  if (!open || Panes.preview()) return;
  if (document.body.classList.contains("ks-mobile") || window.KWelcome?.quiet?.()) return;
  let noted = null;
  try { noted = sessionStorage.getItem(FIRST_OPEN_CLICKED); } catch (e) { /* none */ }
  // clicked here and the serve had not heard: say it again, and a later list (even a cached one) leaves the page normal
  if (noted) { TARGETS_HINT = true; postClicked(); return; }
  if (!me || (hints.targets && hints.targets !== me)) return;     // another page session showed it
  TARGETS_HINT = true;
  const body = document.body;
  body.classList.add("ks-targets-hint");
  const seg = () => document.querySelector('#ksCrumb .ks-crumb-seg[data-level="target"]');
  // a duplicated tab carries this session's id: the click in one turns the others normal too
  if (firstOpenTabs) firstOpenTabs.onmessage = (e) => {
    if (!(e.data && e.data.clicked === "targets" && e.data.session === me)) return;
    drop();
    noteClicked(true);
  };
  const clicked = (e) => {
    if (!e.target.closest || !e.target.closest('#ksCrumb .ks-crumb-seg[data-level="target"]')) return;
    drop();
    try { if (firstOpenTabs) firstOpenTabs.postMessage({ clicked: "targets", session: me }); } catch (err) { /* one tab */ }
    postClicked();
  };
  targetsClick = clicked;
  document.addEventListener("click", clicked, true);
  // claimed once the menu shows a kernel: before that ("Your starting kernels are being built") there is nothing to
  // point at
  const shown = () => { const s = seg(); return !!(s && s.offsetParent !== null && s.textContent && s.textContent !== "\u2014"); };
  const claim = () => {
    // the Welcome opens for the page that won the claim only: two pages that open a new person at once both
    // start red, and the one that lost turns normal
    // (a reply that never comes holds it 4 s at most), and not once the person has clicked the menu meanwhile
    let welcomed = false;
    const welcome = () => {
      if (welcomed || !document.body.classList.contains("ks-targets-hint")) return;
      welcomed = true;
      window.KWelcome?.firstOpen?.();
    };
    const late = setTimeout(welcome, 4000);
    firstOpenPost({ claim: "targets", session: me })
      .then((t) => {
        clearTimeout(late);
        if (!t || (t.ok && t.json && t.json.red === false)) drop();     // null: a visitor's preview claims nothing
        else welcome();
      })
      .catch(() => { clearTimeout(late); welcome(); });
  };
  if (shown()) { claim(); return; }
  const host = document.getElementById("ksCrumb") || document.body;
  const watch = new MutationObserver(() => { if (shown()) { watch.disconnect(); claim(); } });
  watch.observe(host, { subtree: true, childList: true, characterData: true, attributes: true });
}

// When each row the page holds was asked for, so a reply that lands late never takes back a newer row: a whole list
// answers every row as of `listAsked`, and a rows reply (loadSubjectRows) stamps the rows it put in, by "file:<f>"
// and "project:<id>", in `rowAsked`. A reply puts in only the rows it asked for later than the held ones were.
let subjectAsks = 0, listAsked = 0;
const rowAsked = new Map();
// The boot's own kernel's rows, kept after their stand ended with no whole list (bootSubjects giveUp), so that the
// whole list asked before them, landing later still, puts them in as it puts in the held rows asked after it.
let bootRowsKept = null;
// when a read of the list last got the serve's answer, whatever it said (awaitStartingKernel)
let subjectsHeardAt = 0;
// The serve's start kernel as the first answer to a read of the list names it, a cold serve's "loading" answer
// included, or null when that answer failed or named none: a first visit opens it without waiting for the whole list,
// which a cold serve scans for half a minute (app.js main).
let startKernelHeard = null;
const startKernelAnswer = new Promise((r) => { startKernelHeard = r; });
// `early`: the boot's read of the list, asked for already (bootreads.js), which stands for the first ask.
async function loadSubjects(opts, early) {
  // A cold serve answers {loading, retry_ms} during its first scan (docs/CATALOG.md), so ask until it has the list,
  // however long that takes. The first scan after a restart took 17 to 103 s on the live serve, and a page
  // that booted on its own kernel's rows waits here for the whole list. A read that gave up while the serve
  // still said "loading" emptied the list, and those rows with it. After five minutes it asks every 15 s, inside
  // bootSubjects' wait of WHOLE_WAIT_MS for a newer ask, so those rows stand while the asks keep answering. A read that
  // fails, or a "loading" answer slower than about 10 s, still ends their stand, and the list lands in their place.
  const since = Date.now();
  let t, p;
  for (let i = 0; ; i++) {
    const sent = i === 0 ? early : null;
    t = await Panes.sharedRead("subjects", () => {
      const asked = ++subjectAsks;
      return Panes.httpJson("api/subjects?loading_ok=1", opts, sent).then((r) => Object.assign(r, { asked }));
    });   // a failed read empties SUBJECTS, unless a later read is held (below)
    p = t.ok ? t.json : null;
    startKernelHeard(p && typeof p.start_kernel === "string" ? p.start_kernel : null);    // the first call decides
    if (t.ok) subjectsHeardAt = Date.now();
    // (a visitor's preview: the door's answer never changes, so a recorded "loading" is final)
    if (!(p && p.loading === true) || Panes.preview()) break;
    const pause = Date.now() - since < 5 * 60 * 1000 ? Math.max(200, Math.min(+p.retry_ms || 500, 2000)) : 15000;
    await new Promise((r) => setTimeout(r, pause));
  }
  let S = (p && p.ok && Array.isArray(p.projects)) ? p : null;
  // a newer whole list is held already; and a failed read leaves the list alone while any row held was asked later
  if (t.asked < (S ? listAsked : Math.max(listAsked, ...rowAsked.values()))) return SUBJECTS;
  if (!S) { rowAsked.clear(); bootRowsKept = null; }
  if (S) {
    // the held rows a rows reply asked for after this list stay
    const newer = (key) => (rowAsked.get(key) || 0) > t.asked;
    const held = SUBJECTS || bootRowsKept;
    bootRowsKept = null;
    if (held) S = withRows(S, { scratch: held.scratch.filter((r) => r && newer("file:" + r.file)),
                                projects: held.projects.filter((q) => q && newer("project:" + q.id)) });
    listAsked = t.asked;
    for (const [key, asked] of rowAsked) if (asked <= listAsked) rowAsked.delete(key);
  }
  return adoptSubjects(S);
}
function askedOf(key) { return Math.max(listAsked, rowAsked.get(key) || 0); }

// The boot's subjects when its first open needs only its own kernel's rows (app.js main). The whole list can take
// seconds on a store of thousands of kernels, while the rows a build of one kernel can change (GET
// /api/subjects?file=, the read loadSubjectRows makes after a build) take a fraction of that. So the boot asks for
// those rows of the kernel it opens and goes on with whichever lands first: the whole list (`whole`, a loadSubjects
// already under way), or those rows, which then stand for the list until the whole one takes their place
// (adoptSubjects). With no `file`, a reply that is not those rows, or a cold serve's "loading", the boot waits for the
// whole list as before, and so does a boot that holds the whole list already (listAsked). Those rows are stamped as
// loadSubjectRows stamps its own, so the whole list, asked for earlier, never takes back a row they hold. If that read
// fails, or has not answered in WHOLE_WAIT_MS, and no newer read of the list was asked since (each newer one gets its
// own WHOLE_WAIT_MS), the subjects are empty, as after a failed boot read, so nothing waits on it for good; a whole
// list that lands later is applied as the one awaited would have been (adoptSubjects wholeOwed), with the boot's own
// rows in place of its older ones (bootRowsKept). A page stamped as a visitor's preview asks only for the whole list:
// its door answers from a snapshot of one kernel, whose builder records the reads of main's boot and refuses any other
// (studio/cloud/preview_build.py GET_ROUTES), and a one-kernel list is no slower than that kernel's own rows. (A page
// that learns it is a preview from its status alone may ask for the rows first; its door refuses them, and the boot
// waits for the whole list.)
// `share`: the boot opens a share link (share.js), whose kernel lives in the page and is read from the share store
// (GET api/share), not from this serve's catalog. So it needs none of the person's rows: an empty list stands for the
// whole one, the boot reads no rows of any kernel, and the whole list takes its place when it lands.
async function bootSubjects(file, whole, share) {
  if (!(file || share) || listAsked || Panes.preview()) return whole;
  const since = performance.now();
  const asked = ++subjectAsks;
  let j = { ok: true, scratch: [], projects: [] };
  if (!share) {
    const own = Panes.httpJson("api/subjects?loading_ok=1&file=" + encodeURIComponent(file));
    const first = await Promise.race([whole.then(() => null, () => null), own]);
    j = first && first.ok ? first.json : null;
    if (listAsked || !(j && j.ok && j.file === file && Array.isArray(j.scratch) && Array.isArray(j.projects) &&
                       (heldScratch(j, file) || projectOf(j, file)))) return whole;
    j.scratch.forEach((r) => { if (r) rowAsked.set("file:" + r.file, asked); });
    j.projects.forEach((q) => { if (q) rowAsked.set("project:" + q.id, asked); });
  }
  // the read failed or has not answered: unless a newer read of the list was asked since, which gets its own wait
  const giveUp = (after) => () => {
    if (subjectsPartialSince === null) return;
    if (subjectAsks > after) { setTimeout(giveUp(subjectAsks), WHOLE_WAIT_MS); return; }
    bootRowsKept = SUBJECTS;
    adoptSubjects(null);
  };
  whole.then(giveUp(asked), giveUp(asked));
  setTimeout(giveUp(asked), WHOLE_WAIT_MS);
  adoptSubjects(j, since);
}
// the boot note's own limit for a boot whose reads never come back (bootnote.js)
const WHOLE_WAIT_MS = 25000;
// Settles when the boot's own rows stop standing for the list (adoptSubjects): any whole list landed, or the read failed.
let wholeSubjects = Promise.resolve(), wholeLanded = null;
// Whether the boot's own rows stood for the list and no whole list has landed since (wholeListLanded owed).
let wholeOwed = false;
// When the boot opened with only its own kernel's rows (bootSubjects), since when the whole list has been on its way
// (performance.now(), for the picker's wait); null while SUBJECTS is a whole list or no list.
let subjectsPartialSince = null;
// Whether SUBJECTS says what `file` is: always, unless it holds only the boot's own rows, which say it for the kernel
// on screen and the kernels those rows name. Any other kernel may be archived or a project's, so no list offers it
// (crumbChoices, hiddenScratchEntries) until the whole list lands. The phone's native kernel menu (fillKernelSel) lists
// every kernel meanwhile, grouped as the held rows can, and is filled again when the whole list lands.
function subjectsName(file) {
  return subjectsPartialSince === null || file === loadedFile || heldScratch(SUBJECTS, file) || !!projectOf(SUBJECTS, file);
}
// A click on the target menu while the boot's own rows stand for the list: noted as targetsHint notes its own, so the
// first-open hint the whole list brings does not ask for a click the person has made.
function earlyTargetsClick(e) {
  if (e.target.closest && e.target.closest('#ksCrumb .ks-crumb-seg[data-level="target"]')) noteClicked(true);
}
// The whole list in place of the boot's own rows: the menu's groups and the open picker's rows come from it, and the
// kernel on screen is announced again, with its project's files, if the whole list places it elsewhere (a project's
// target opened while only the boot's rows were held resolved as scratch). Not while a load is under way, which
// announces for itself. A failed read of the list (no subjects) leaves the kernel on screen under the coordinates it
// opened with, and the first whole list that lands after it does all of this (adoptSubjects wholeOwed). A new person's
// starting kernels, which only the whole list names, are followed from here once the boot has navigated (before that,
// navigateBoot follows them from this list).
function wholeListLanded() {
  if (LAST_INDEX) fillKernelSel(LAST_INDEX);
  if (window.Picker && Picker.refresh) Picker.refresh();
  if (!SUBJECTS) return;
  if (SUBJECTS.starting_pending && navSeen) keepListingOnce();
  const cur = window.KSubject ? KSubject.current() : null;
  if (!cur || !loadedFile || cur.file !== loadedFile || loadTarget !== loadedFile) return;
  const c = KSubject.resolveCoords(SUBJECTS, loadedFile, FUNC);
  const moved = c.project !== cur.project || c.target !== cur.target;
  // a look names its own version (announceSubject publishes it)
  if (moved || (!LOOK && c.version !== cur.version)) announceSubject();
  if (moved) refreshProjectFiles();
}

// After a build of one kernel, the rows it can change (GET /api/subjects?file=, serve/subjects.py _family_rows) take
// the place of the ones held: its own row, its reference twin's, and a target's whole project, whose other targets
// read its revision. The list of 435 kernels took 2.4 to 4 s on the live serve after every build. A kernel the held
// list does not name (a new or renamed build), and a reply that does not fit it, read the whole list. The caller
// holds a list.
async function loadSubjectRows(file, opts) {
  // the boot's own rows are no list to put rows in: the whole list, already on its way, answers
  if (subjectsPartialSince !== null || !(heldScratch(SUBJECTS, file) || projectOf(SUBJECTS, file)))
    return loadSubjects(opts);
  const asked = ++subjectAsks;
  const t = await Panes.httpJson("api/subjects?file=" + encodeURIComponent(file), opts);
  // a later read answered this kernel already: whatever this reply says, nothing is read again
  const project = SUBJECTS && projectOf(SUBJECTS, file);
  if (Math.max(askedOf("file:" + file), project ? askedOf("project:" + project.id) : 0) > asked) return SUBJECTS;
  const j = t.ok ? t.json : null;
  const reply = j && j.ok && j.file === file && Array.isArray(j.scratch) && Array.isArray(j.projects) ? j : null;
  if (!(reply && SUBJECTS && fitsRows(SUBJECTS, reply))) return loadSubjects(opts);
  const rows = { scratch: reply.scratch.filter((r) => askedOf("file:" + r.file) < asked),
                 projects: reply.projects.filter((q) => askedOf("project:" + q.id) < asked) };
  rows.scratch.forEach((r) => rowAsked.set("file:" + r.file, asked));
  rows.projects.forEach((q) => rowAsked.set("project:" + q.id, asked));
  return adoptSubjects(withRows(SUBJECTS, rows));
}
function heldScratch(S, file) { return S.scratch.some((r) => r && r.file === file); }
// the project `S` holds whose target builds `file`
function projectOf(S, file) {
  return S.projects.find((q) => (q.targets || []).some((t) => t.artifact_name + ".json" === file));
}
// Whether a rows reply fits the list `S`: it still has the kernel's own row and its project, and names no project `S`
// does not hold. One that does not is no row's answer, and the whole list says what is left.
function fitsRows(S, reply) {
  const project = projectOf(S, reply.file);
  return !(heldScratch(S, reply.file) && !heldScratch(reply, reply.file)) &&
    !(project && !reply.projects.some((q) => q.id === project.id && projectOf(reply, reply.file))) &&
    reply.projects.every((q) => S.projects.some((h) => h.id === q.id));
}
// `S` with `rows` in place of its own: a shallow copy, so SUBJECTS is still one payload replaced whole, which the
// memos keyed on it (subjIndex, app.js selectorInputsSig) rely on.
function withRows(S, rows) {
  const scratch = S.scratch.slice(), projects = S.projects.slice();
  for (const r of rows.scratch) {
    const i = scratch.findIndex((x) => x && x.file === r.file);
    if (i >= 0) scratch[i] = r; else scratch.push(r);
  }
  for (const q of rows.projects) {
    const i = projects.findIndex((x) => x && x.id === q.id);
    if (i >= 0) projects[i] = q; else projects.push(q);
  }
  return Object.assign({}, S, { scratch, projects });
}

// `partialSince`: S is only the boot's own kernel's rows (bootSubjects), asked for at that performance.now().
function adoptSubjects(S, partialSince) {
  const partial = partialSince != null;
  const ended = subjectsPartialSince !== null && !partial;
  // the first whole list since those rows stood, even one that lands after a failed read ended their stand
  const landed = !partial && !!S && wholeOwed;
  if (landed) wholeOwed = false;
  if (partial && subjectsPartialSince === null) {
    wholeOwed = true;
    wholeSubjects = new Promise((r) => { wholeLanded = r; });
    document.addEventListener("click", earlyTargetsClick, true);
  }
  if (ended) document.removeEventListener("click", earlyTargetsClick, true);
  subjectsPartialSince = partial ? partialSince : null;
  const launch = window.LaunchPanel?.subject?.();
  const compare = () => launch && LaunchRules.compareTarget(launch.name);
  const previousCompare = compare();
  SUBJECTS = S;
  indexCatalogMeta(SUBJECTS);
  // the first-open hint and the first list's waiters (welcome.js) are the whole list's
  if (!partial) {
    targetsHint(SUBJECTS);
    if (subjectsKnown) { subjectsKnown(); subjectsKnown = null; }
  }
  // the notice under the header (staleness.js) follows the kernel on screen
  window.KFreshness?.paint(loadedFile);
  paintCopyBanner();
  if (window.KSubject) KSubject.adopt(SUBJECTS);
  // A late list can supply the default without changing the subject or its version.
  if (compare() !== previousCompare) window.LaunchPanel.paintBusy();
  // a project's gpu_type steers its targets' next build (boundary.js projectGpu): the SASS chip and popover repaint
  try { document.dispatchEvent(new CustomEvent("kscope:plan-pin")); } catch (e) { /* no listener */ }
  // The project pane may have painted #projSel before this landed: re-title its options in place.
  retitleProjectSel();
  // the waits end first (their reactions run after this task, so after the repaint): a repaint that throws holds none
  if (ended) wholeLanded();
  if (ended || landed) wholeListLanded();
  return SUBJECTS;
}

// A no-op before the pane paints: its own paint reads AppLive.tips.
function retitleProjectSel() {
  const sel = document.getElementById("projSel");
  if (!sel) return;
  [...sel.options].forEach(o => {
    if (!o.value) return;
    const p = ((SUBJECTS && SUBJECTS.projects) || []).find(
      x => x && x.id === o.value);
    if (p) o.title = projectTip(p);
  });
}

// Tags and archive flags are the serve's (serve/catalog_ops.py); a row without them hides nothing.
const HIDDEN_TAGS = ["probe", "smoke"];
let CATALOG_META = new Map();
let ARCHIVED_PROJECT_FILES = new Set();
// file -> `tutorial {order, of, title}` of a serve's baked tutorial kernels.
let TUTORIALS = new Map();
function cleanTutorial(t) {
  if (!t || typeof t !== "object") return null;
  const order = Number(t.order), of = Number(t.of);
  if (!Number.isInteger(order) || order < 1) return null;
  const out = { order, of: Number.isInteger(of) && of >= order ? of : order,
                title: String(t.title == null ? "" : t.title).trim() };
  // this arch shows no recording of it (tutorial_bundle.NOT_RECORDED_HERE): the row's badge
  const nr = typeof t.not_recorded === "string" ? t.not_recorded.trim() : "";
  if (nr) out.not_recorded = nr.slice(0, 300);
  return out;
}
const NOT_RECORDED_BADGE = "not recorded on this arch";
const tutorialOf = (k) => (k && k.file && TUTORIALS.get(k.file)) || null;
function indexCatalogMeta(S) {
  window.KFreshness?.adopt(S);
  CATALOG_META = new Map();
  ARCHIVED_PROJECT_FILES = new Set();
  TUTORIALS = new Map();
  ((S && S.scratch) || []).forEach(r => {
    if (!r || typeof r.file !== "string") return;
    const tut = cleanTutorial(r.tutorial);
    if (tut) TUTORIALS.set(r.file, tut);
    const tags = Array.isArray(r.tags) ? r.tags : [];
    if (tags.length || r.archived === true)
      CATALOG_META.set(r.file, { tags, archived: r.archived === true });
  });
  ((S && S.projects) || []).forEach(p => {
    if (p && p.archived === true)
      (p.targets || []).forEach(t => {
        if (t.artifact_name) ARCHIVED_PROJECT_FILES.add(t.artifact_name + ".json");
      });
  });
}
function tagsOf(k) {
  if (k && Array.isArray(k.tags)) return k.tags;
  const m = k && k.file ? CATALOG_META.get(k.file) : null;
  return (m && m.tags) || [];
}
const kernelHidden = (k) => tagsOf(k).some(t => HIDDEN_TAGS.includes(t));
// A kernel's reference twin `<kernel>__ref` is part of its kernel (serve/ref_blocks_build.py:twin_of): no list
// shows it. One whose kernel is not in `files` (every catalog file) is a plain row, so nothing it holds is out of
// reach, and an import keeps the name its subject gave it.
function twinBase(k, files) {
  const file = String((k && k.file) || "");
  if (!KSubject.isTwin(file)) return null;
  const base = KSubject.kernelOf(file) + ".json";
  return files.has(base) && k.origin !== "import" ? base : null;
}
function listedKernels(entries) {
  const files = new Set(entries.map(k => k.file));
  return entries.filter(k => !twinBase(k, files));
}
// The kernel file whose twin `file` is, by the same rule over the catalog the page holds, else null. A twin opened
// as the subject (the ref chip's "Open the reference", a deep link) is read-only, because its kernel's builds make it.
function twinOfFile(file) {
  const f = String(file || "");
  return f ? twinBase(KINDEX[f] || { file: f }, new Set(Object.keys(KINDEX))) : null;
}
// the picker badge's word for a kernel that cannot run as built (staleness.js badge): "edited" when only the person's
// own saved edit is unbuilt, "outdated" for any other reason, "error" for an edit that does not compile, or "B200 only"
// for a kernel whose own arch no GPU here runs; its tip says why
const markOf = (k) => {
  const b = k && window.KFreshness?.badge(k.file);
  return b && (b.kind === "stale" || b.kind === "elsewhere") ? b : null;
};
const markWord = (k) => markOf(k)?.text || null;
const markTip = (k) => markOf(k)?.title || "";

function kernelArchived(k) {
  if (!k || !k.file) return false;
  const m = CATALOG_META.get(k.file);
  return !!(m && m.archived) || ARCHIVED_PROJECT_FILES.has(k.file);
}
const showHiddenKernels = () => KSettings.get("picker.showHidden");

// The visible way back to what is filtered out; it only writes set() (docs/SETTINGS.md).
function wireHiddenKernels() {
  const b = $("kernelHidden");
  if (b) b.onclick = () => KSettings.set("picker.showHidden", !showHiddenKernels());
  KSettings.on("picker.showHidden", () => {
    if (LAST_INDEX) fillKernelSel(LAST_INDEX);
    if (window.Picker && Picker.refresh) Picker.refresh();
  });
}

// The picker must name any artifact the app loads, even one the catalog lacks or the filter hides.
function ensureKernelOption(file) {
  const ksel = $("kernel");
  if (!file) return;
  // the browser-only view's option is shown, never picked (app_load.js), and is called by the view's own name, also
  // when a catalog refill makes it again
  const own = !!window.KBrowserKernel && file === KBrowserKernel.FILE;
  let o = [...ksel.options].find(o => o.value === file);
  if (o && !own) return;
  if (!o) {
    o = document.createElement("option");
    o.value = file;
    o.title = catalogTip(KINDEX[file]) || file;
    o.disabled = own;
    ksel.appendChild(o);
  }
  o.textContent = (own && KBrowserKernel.label()) || (KINDEX[file] && KINDEX[file].kernel) || file.replace(/\.json$/, "");
}

// One <optgroup> per project (built targets in doc order), then the unclaimed as `scratch`; null if flat.
function kernelGroups(entries, subjects) {
  const projects = (subjects && subjects.projects) || [];
  // Flat only when there is nothing to group: an archived kernel still gets its Archive group.
  if (!projects.length && !entries.some(kernelArchived)) return null;
  const byFile = new Map(entries.map(k => [k.file, k]));
  const claimed = new Set();
  const take = (file, label) => {
    const k = byFile.get(file);
    if (!k || claimed.has(file)) return null;
    claimed.add(file);
    return label == null ? k : Object.assign({}, k, { label });
  };
  const groups = projects.map(p => {
    const rows = [];
    (p.targets || []).forEach(t => {
      const row = take((t.artifact_name || "") + ".json",
                       t.id);
      if (!row) return;
      rows.push(row);
      entries.forEach(v => {
        if (v.variant && v.base === row.kernel && take(v.file)) rows.push(v);
      });
    });
    return { label: p.name || p.id, entries: rows, project: p };
  }).filter(g => g.entries.length).sort(byLabel);
  // index.json is in insertion order, which reads as random; scratch has no author, so it sorts by label.
  const rest = kernelsByLabel(entries.filter(k => !claimed.has(k.file)));
  const restArchived = rest.filter(kernelArchived);
  if (!groups.length && !restArchived.length) return null;
  // Projects in picker.js's order (by category, then name); optgroups cannot nest, so the label carries the category.
  const cat = (g) => g.project.category || "";
  const out = groups.filter(g => !g.project.archived).sort((a, b) =>
    (!cat(a) - !cat(b)) || _LABEL_COLLATOR.compare(cat(a), cat(b)) ||
    byLabel(a, b));
  out.forEach(g => { if (cat(g)) g.label = cat(g) + " · " + g.label; });
  const restLive = rest.filter(k => !kernelArchived(k));
  if (restLive.length) out.push({ label: KSubject.DEFAULT_PROJECT, entries: restLive });
  const arch = [];
  groups.filter(g => g.project.archived).forEach(g => g.entries.forEach(k =>
    arch.push(k.variant ? k : Object.assign({}, k, { label:
      `${g.project.name || g.project.id} / ` +
      (k.label != null ? k.label : k.kernel) }))));
  restArchived.forEach(k => arch.push(k));
  if (arch.length) out.push({ label: "Archive", entries: arch, archive: true });
  return out.length ? out : null;
}

// A base kernel and its variants form one top-level <optgroup>, or indented options inside a project group.
function emitKernelOptions(host, entries, nested) {
  const variantsByBase = {};
  entries.forEach(k => {
    if (k.variant && k.base) (variantsByBase[k.base] || (variantsByBase[k.base] = [])).push(k);
  });
  const isKid = (k) => !!(k.variant && k.base && variantsByBase[k.base]);
  const emitted = new Set();
  const optionFor = (k, label) => {
    const o = document.createElement("option");
    o.value = k.file;
    o.textContent = (label != null ? label : (k.label != null ? k.label : k.kernel)) +
      // the tick is the split's proof: a verbatim or quick build (verify "off" or "quick", the index row's verbatim or
      // quick) proved no split
      (k.identical && !k.verbatim && !k.quick ? " ✓" : "") + (markWord(k) ? ` (${markWord(k)})` : "");
    // the native select is the phone picker: the same block the desktop rows hover
    o.title = catalogTip(k) || k.file;
    emitted.add(k.file);
    return o;
  };
  const variantLabel = (v) => "└ " + (v.variant || v.kernel) + " variant";
  entries.forEach(k => {
    if (emitted.has(k.file)) return;
    if (isKid(k)) return;
    const kids = ((!k.variant && variantsByBase[k.kernel]) || []).filter(v => !emitted.has(v.file));
    if (kids && kids.length && !nested) {
      const g = document.createElement("optgroup");
      g.label = k.kernel + " + variants";
      g.appendChild(optionFor(k));
      kids.forEach(v => g.appendChild(optionFor(v, variantLabel(v))));
      host.appendChild(g);
    } else {
      host.appendChild(optionFor(k));
      if (kids) kids.forEach(v => host.appendChild(optionFor(v, variantLabel(v))));
    }
  });
  // a variant whose base is not catalogued is surfaced, never silently unreachable
  entries.forEach(k => {
    if (emitted.has(k.file)) return;
    host.appendChild(optionFor(k, isKid(k) ? variantLabel(k) : null));
  });
}

// Rebuild the kernel selector, keeping the selection when its artifact still exists.
let LAST_INDEX = null;
function fillKernelSel(idx) { withRowVersions(() => fillKernelSelPass(idx)); }
// The kernel list as the page looks kernels up (KINDEX by file, LAST_INDEX whole), without the menu: the boot names
// the kernel it opens from these before it fills the menu (app.js main).
function indexKernels(idx) {
  KINDEX = {};
  LAST_INDEX = idx;
  (idx.kernels || []).forEach(k => { KINDEX[k.file] = k; });
}
function fillKernelSelPass(idx) {
  indexKernels(idx);
  const ksel = $("kernel"), cur = ksel.value || loadTarget || "";
  ksel.innerHTML = "";
  const entries = idx.kernels || [];
  const listed = listedKernels(entries);
  const shown = (showHiddenKernels() ? listed
    : listed.filter(k => !kernelHidden(k) || k.file === cur))
    .filter(k => !agentCopyOf(k.file) || showHiddenKernels() || k.file === cur);
  const groups = kernelGroups(shown, SUBJECTS);
  // No project claims anything (no subjects read): order by the text the menu shows.
  if (!groups) emitKernelOptions(ksel, kernelsByLabel(shown), false);
  else groups.forEach(g => {
    const og = document.createElement("optgroup");
    og.label = g.label;
    og.title = g.project ? projectTip(g.project)
      : g.archive ? "archived projects and kernels — restore one from " +
        "the search picker's ⋯ menu"
      : "default project — every artifact no project claims";
    if (!g.project) og.dataset.tip = "help";
    emitKernelOptions(og, g.entries, true);
    ksel.appendChild(og);
  });
  // The artifact on screen can be off-index (a load raced the catalog): keep naming and selecting it.
  if (cur) { ensureKernelOption(cur); ksel.value = cur; }
  holdVariantBannerRow();
  syncHiddenKernelsBtn();
}

// Hidden when nothing is filtered out; announceSubject re-runs it because a deep link can select a hidden kernel.
function syncHiddenKernelsBtn() {
  const b = $("kernelHidden");
  if (!b) return;
  const entries = (LAST_INDEX && LAST_INDEX.kernels) || [];
  const cur = $("kernel").value || loadTarget || "";
  const n = entries.filter(k => kernelHidden(k) && k.file !== cur).length;
  b.hidden = n === 0;
  b.textContent = showHiddenKernels() ? `hide ${n} probe/smoke` : `show hidden (${n})`;
  b.title = `${n} kernel(s) tagged ${HIDDEN_TAGS.join(" or ")}; the picker ` +
    `hides them by default`;
}

// Two sources can build one kernel name, so a variant's base must share its absolute source path; no guessing.
function sameSource(abs, src) {
  return !!abs && !!src && String(src).startsWith("/") && String(abs) === String(src);
}
function variantBaseFile(v) {
  const own = Object.values(KINDEX).filter(k => k && !k.variant && k.kernel === v.base &&
    sameSource(v.base_source, k.source));
  return own.length === 1 ? own[0].file : null;
}
function variantEntriesOfBase(base) {
  return Object.values(KINDEX).filter(k => k && k.variant && k.base === base.kernel);
}
// "SASS vs" another build: B is that artifact's saved version, looked up; only SASS and Source diff it.
function pairButtonFor(file, label) {
  const vid = file && VINDEX && (VINDEX.aliases || {})[file];
  const kernel = String(file || "").replace(/\.json$/, "");
  return vid ? `<button type="button" class="vb-diff" data-pair-v="${esc(vid)}" ` +
    `data-pair-l="${esc(label)}" title="B = ${esc(kernel)} (${esc(shortVid(vid))}) on the ` +
    `state bar: the SASS and Source panes diff this build against it (run results stay ` +
    `this build's)">SASS vs ${esc(label)}</button>` : "";
}

// In a catalog with variants the banner row is reserved, so its appearance does not move every pane.
let variantBannerSettled = false;
function holdVariantBannerRow() {
  const el = $("variantBanner");
  if (!el || el.innerHTML) return;
  // Reserve only until the first artifact answers: later switches repaint every pane anyway.
  const hold = !variantBannerSettled &&
    Object.values(KINDEX).some(k => k && k.variant && k.base);
  el.style.display = hold ? "" : "none";
  el.style.visibility = hold ? "hidden" : "";
}

// A variant is a different compilation of its base, and the SASS difference is the product. The only
// verified identity is split == unsplit within the variant; cross-side identity is never claimed.
function renderVariantBanner(file) {
  const el = $("variantBanner");
  if (!el) return;
  el.onclick = (e) => {
    const b = e.target.closest ? e.target.closest("[data-pair-v]") : null;
    if (b && window.KPair) KPair.set(b.dataset.pairV, b.dataset.pairL || "");
  };
  const entry = KINDEX[file] || {};
  const v = DATA && DATA.variant;

  if (v || entry.variant) {
    const name = (v && v.name) || entry.variant || "unknown";
    const bkern = entry.base || "unknown";
    const desc = (v && v.description) || "unknown";
    const verified = (DATA && typeof DATA.verified === "boolean") ? DATA.verified : null;
    // a page rebuild keeps the variant's row (recompile_persist.py index_entry), and one built as written (verify
    // "off") or quick carries verified: true though it proved nothing
    const mode = Waveform.splitMode(DATA);
    const vstate = mode === "off"
      ? '<span class="vb-note">built as written: no split within the variant, so nothing to prove</span>'
      : mode === "quick"
      ? '<span class="vb-note">quick split: the variant as written, its rows placed by one split compile, nothing proved</span>'
      : verified === true
      ? '<span class="vb-ok">split == unsplit within the variant ✓ verified</span>'
      : verified === false
        ? '<span class="vb-bad">split == unsplit within the variant ✗ NOT verified</span>'
        : '<span class="vb-bad">split == unsplit within the variant — unknown</span>';
    const rc = v && v.relocation_check;
    const reloc = (rc && rc.identical === true)
      ? '<span class="vb-note">· base↔variant diff = the variant delta alone</span>'
      : (rc && rc.identical === false)
        ? `<span class="vb-bad" title="${esc(rc.note || "")}">· ⚠ relocation check FAILED — the diff may include move artifacts, not just the delta</span>`
        : '<span class="vb-note">· relocation check: unknown</span>';
    const bf = variantBaseFile(entry);
    // the base's saved build is named by the version catalog: until that lands, the banner says so
    const diff = pairButtonFor(bf, "base") ||
      (bf && !VINDEX ? '<span class="vb-note">' + KElapsed.wait("loading the base's saved builds…") + '</span>'
        : bf ? '<span class="vb-note" title="A run or a rebuild of the base on the live serve saves one">' +
            '(no saved build of the base to compare with yet)</span>'
          : '<span class="vb-note">(base build not identified)</span>');
    el.innerHTML =
      '<span class="vb-tag">variant</span>' +
      `<b class="vb-name">${esc(name)}</b> ` +
      `<span class="vb-desc">${esc(desc)}</span> ` +
      `<span class="vb-warn">✗ NOT SASS-identical to base “${esc(bkern)}” (by design)</span> ` +
      '<span class="vb-sep">· only verified identity:</span> ' + vstate + ' ' +
      reloc + ' ' + diff;
    el.className = "vb-variant";
    el.style.display = "";
    el.style.visibility = "";
    return;
  }

  const kids = variantEntriesOfBase(entry);
  if (kids.length) {
    const links = kids.map(k => {
      const label = k.variant || k.kernel;
      const sw = `<a class="vb-vlink" href="#kernel=${encodeURIComponent(k.file)}">${esc(label)}</a>`;
      const pb = variantBaseFile(k) === file ? pairButtonFor(k.file, label) : "";
      const d = pb ? " " + pb : "";
      return `<span class="vb-chip">${sw}${d}</span>`;
    }).join(" ");
    el.innerHTML =
      '<span class="vb-tag vb-tag-base">variants</span>' +
      '<span class="vb-desc">alternative compilations of this kernel (each a different build, diffed against this base):</span> ' +
      links;
    el.className = "vb-base";
    el.style.display = "";
    el.style.visibility = "";
    return;
  }

  el.className = "";
  el.innerHTML = "";
  variantBannerSettled = true;
  holdVariantBannerRow();
}
