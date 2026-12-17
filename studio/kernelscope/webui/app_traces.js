"use strict";
// The main view's page state and its value traces (data/tindex.json): app_*.js share one
// top-level scope and load in order before app.js, whose main() starts the page.

let DATA = null, FUNC = null, RM = null;
let workingArtifactEpoch = 0;
// Compile records; navigation selects one and never writes derived rows into the artifact.
let COMPILE_FUNCTIONS = {};
let ACTIVE_SASS_TARGET = 0;
let ACTIVE_SASS_META = null;
let ACTIVE_SASS_OVERRIDES = new Map();
let SASS_BINARY_VIEW = "active";
// A retained history node opened read-only (a ktime shard cubin, say) without adopting it; see peekPatchSass.
let peekSassTok = 0;
let PATCH_PEEK = null;
const ACTIVE_SASS_CACHE = new Map();   // name:pN:sha:function -> exact analysis
let activeSassTok = 0;
let installingActiveSass = false;

// A function's rows, else undefined: an own key only, so a link's "constructor" names no function.
function functionSection(fn) {
  return (PATCH_PEEK && PATCH_PEEK.fn === fn) ? PATCH_PEEK.rows
    : SASS_BINARY_VIEW === "active" && ACTIVE_SASS_OVERRIDES.has(fn)
      ? ACTIVE_SASS_OVERRIDES.get(fn) : COMPILE_FUNCTIONS && Object.hasOwn(COMPILE_FUNCTIONS, fn)
        ? COMPILE_FUNCTIONS[fn] : undefined;
}

let artifactProjection = null;
function artifactData() {
  const selection = [DATA, COMPILE_FUNCTIONS, ACTIVE_SASS_OVERRIDES, SASS_BINARY_VIEW, PATCH_PEEK];
  if (!artifactProjection || selection.some((value, i) => value !== artifactProjection.selection[i])) {
    artifactProjection = { selection, data: Object.assign({}, DATA, {
      functions: Object.fromEntries(Object.keys(COMPILE_FUNCTIONS).map(fn => [fn, functionSection(fn)]))
    }) };
  }
  return artifactProjection.data;
}
// Inline-SASS builds compile to marker loops before the patch lands; the pane hides them unless revealed.
let INSASS_PATCHING = null;
// The active-SASS analysis is in flight, so the rows on screen are the unpatched marker loops.
let INSASS_ACTIVE_LOADING = false;
let INSASS_PREPATCH_VIEW = false;
let INSASS_LAST_PATCHED = null;
let INSASS_VEIL_PAINTED = false;
let ACTIVE_SASS_RESOLVED = false;
let sassCounts = {};
let sassFull = [];        // this function's rows BEFORE sasstail.js drops the pad
let sassHidden = 0;
let bindings = [], byReg = {};
let partForBinding = [];
let bindingForPart = {};
// FILES: the build's sources, main first (part indices stay global into DATA.parts). LIBFILES: embedded
// read-only library headers, shown as "lib" tabs so line attribution has a target.
let FILES = [], LIBFILES = [], MAIN = null, activeFile = null;
// The project's doc files that are not in this build, listed so a new file is editable in place.
let EXTRAFILES = [];
let PROJCTX = null;
let projFilesTok = 0;
let pendingSrcFile = null;
let switchingFile = false;
let retargetingFunc = false;     // owned by refreshTraces across its selectFunc
let KINDEX = {};
// Only the latest selection paints: a late body of kernel A must never clobber B's UI.
let loadTok = 0;
let loadedFile = null;
let loadFailure = null;
let loadTarget = null;
// The deep link's function/version, applied when that artifact paints; one slot, newest wins.
let hashExtras = null;
// Look mode (docs/ux/HISTORY_STATE_CONTRACTS.md §1.5): LOOK is the frozen version on screen, lookWant the
// newest request. Modules that would act on the working copy check KSubject.looking() and stand down.
let LOOK = null;
let lookWant = null;
// vindex.json: every artifact's versions. Null when absent, which leaves the version crumb disabled.
let VINDEX = null;
let vindexAsked = 0, vindexHeld = 0;    // the newest read asked for, and the newest one applied
// A build reply's version row applied into the catalog (app.js:applyVersionRow), with the read count then: a read
// asked before it may not hold the row, so the row is put back on top when that read lands.
let vindexRows = [];
async function loadVindex(opts) {
  const ask = ++vindexAsked;
  // One shared read per refresh: the projection is one large file, and both writers below end the share first.
  // Not copied per sharer: VINDEX is the only holder, and putVersionRow replaces rows by id.
  // A busy store's 503 is asked again after its Retry-After (httpJsonRetry), so a serve's start or a restore never
  // leaves the version crumb disabled until the next page load.
  const t = await Panes.sharedRead("vindex",
    () => httpJsonRetry("data/vindex.json", opts), { copy: false });
  // a read that failed (a dropped connection, a body cut short) keeps the catalog the page holds: every trace is
  // judged against it; so does an older read landing after a newer one was applied (it would move the working
  // state back)
  const good = t.ok && t.parsed !== false;
  if ((!good && VINDEX) || ask < vindexHeld) return;
  if (good) vindexHeld = ask;
  const v = good ? t.json : null;
  // The same acceptance as versions.py load_catalog: a look-alike file must not enable the chip.
  VINDEX = (v && v.schema === "lineinfo-split/vindex@1" &&
            Array.isArray(v.versions)) ? v : null;
  vindexRows = vindexRows.filter(r => r.at >= ask);
  if (VINDEX && typeof putVersionRow === "function") vindexRows.forEach(r => putVersionRow(r.row));
  if (window.KVName) KVName.index(VINDEX ? VINDEX.versions.map(x => x && x.id) : []);
  if (typeof noteShown === "function") noteShown();
  // the trace was judged against the catalog the page held then: one that names the build on screen differently,
  // or a version's lineage it lacked, judges it again (noteShown repaints only when the working state moves)
  if (typeof FUNC !== "undefined" && FUNC && traceJudgedStale(FUNC)) updateWavePane(FUNC);
  if (window.KStateBar) KStateBar.repaint();
  if (window.KSassArch) KSassArch.paint();   // the build time is the version's
  // its "SASS vs base" button names the base's saved version (typeof: tests lift this function bare)
  if (loadedFile && typeof renderVariantBanner === "function") renderVariantBanner(loadedFile);
}
document.addEventListener("kscope:vnames", () => {
  if (window.Breadcrumb && Breadcrumb.render && window.KSubject && KSubject.current)
    Breadcrumb.render(KSubject.current());
});
// An apply or revert snapshots a new version, so the crumb's projection is read again.
document.addEventListener("sass-history-changed", (e) => {
  Panes.readChanged("vindex", e);
  loadVindex();
});

let sassInsns = [];
let regDataflow = KSettings.get("sass.regDataflow");

const esc = Panes.esc, hex = Panes.hex;
// nvdisasm lineinfo names files by basename while project files carry relative paths.
const baseOf = (p) => String(p || "").split("/").pop();
// Imported artifacts (docs/IMPORT_BINARY.md §6) join by exact display path: three core.py stay three files.
function isImportedArtifact(d) { return !!d && d.origin === "import"; }
const fileKeyOf = (p) => (isImportedArtifact(DATA) ? String(p || "") : baseOf(p));

// Value traces join to the artifact by function name; sub_id -> part goes through Waveform.traceJoin.
let TINDEX = null;
let traceCatalogError = null;
// The trace catalog reads in the order they started, and the one whose answer TINDEX and traceCatalogError hold (0 until
// the first lands): a read that lands after a newer one's answer was installed changes neither, whoever asked for it.
let traceCatalogAsked = 0, traceCatalogHeld = 0;
let traceLoadError = null;
// An advisory note painted with the waveform. traceLoadError hides the pane, so a note never uses it.
let traceNote = null, traceNoteWord = null;

// data/ fetches can race the serve's 30 s keep-alive close, and a busy store answers 503 with a Retry-After, so
// a dropped connection, a 5xx, a 408 or a 429 is asked again, FETCH_RETRY.tries times in all within
// FETCH_RETRY.withinMs, after the serve's Retry-After or 350 ms. A failure after that, or one whose Retry-After ends
// past that time, surfaces: the page never asks again sooner than the serve said.
const FETCH_RETRY = { tries: 4, withinMs: 10000 };
// The milliseconds to wait before asking a failed read again, or -1 when it is not asked again: its `status` (none for
// a dropped connection), its response's Retry-After header (`res`), the attempt that failed and the time to stop.
function fetchRetryWait(status, res, attempt, until) {
  const again = status === undefined || status >= 500 || status === 408 || status === 429;
  if (!again || attempt + 1 >= FETCH_RETRY.tries) return -1;
  const after = PanesBase.retryAfterMs(res);
  const wait = after > 0 ? after : 350;
  return Date.now() + wait > until ? -1 : wait;
}
async function fetchJsonRetry(url, signal) {
  const until = Date.now() + FETCH_RETRY.withinMs;
  for (let attempt = 0; ; attempt++) {
    try {
      const r = await (typeof BuildProfile !== "undefined" ? BuildProfile.fetch : fetch)(url, { cache: "no-store", signal });
      if (!r.ok) {
        const error = new Error("HTTP " + r.status);
        error.status = r.status;
        error.res = r;
        throw error;
      }
      return await r.json();
    } catch (e) {
      if (e && e.name === "AbortError") throw e;
      const wait = fetchRetryWait(e.status, e.res, attempt, until);
      if (wait < 0) throw e;
      await new Promise((res) => { setTimeout(res, wait); });
    }
  }
}
// Panes.httpJson for a reader that keeps its reply object, asking again as fetchJsonRetry does when the serve answers
// a 5xx, a 408 or a 429, such as a catalog's 503 while a serve starts or a restore holds the store. A reply that
// never left (a dropped connection, an abort) and any other answer come back as they are.
async function httpJsonRetry(url, opts) {
  const until = Date.now() + FETCH_RETRY.withinMs;
  for (let attempt = 0; ; attempt++) {
    const t = await Panes.httpJson(url, opts);
    if (!t.sent || t.ok) return t;
    const wait = fetchRetryWait(t.status, t.res, attempt, until);
    if (wait < 0) return t;
    await new Promise((res) => { setTimeout(res, wait); });
  }
}

// Reads the trace catalog and installs its answer, a failed read as its error, with the cached copies of `files` (of
// every trace without them) dropped. True when this read's answer is installed, false when a newer one's already was.
async function loadTraceCatalog(files) {
  const ask = ++traceCatalogAsked;
  let catalog = null, error = null;
  try { catalog = await fetchJsonRetry("data/tindex.json"); }
  catch (e) { error = "trace catalog fetch failed — reload the page"; }
  if (ask < traceCatalogHeld) return false;
  traceCatalogHeld = ask;
  TINDEX = catalog;
  traceCatalogError = error;
  (TINDEX && files && files.length ? files : Object.keys(traceCache)).forEach(f => { delete traceCache[f]; });
  Object.keys(tdiffCache).forEach(f => { delete tdiffCache[f]; });
  return true;
}
// A trace catalog was installed after the function on screen was judged: its trace is judged again against it, as
// loadVindex judges it again against a version catalog.
function traceCatalogLanded() {
  if (FUNC && traceJudgedStale(FUNC)) updateWavePane(FUNC);
}
let TRACE = null;
let traceJoinMap = null;
let traceTok = 0;
let waveTok = 0;
let traceRefreshTok = 0;
const traceCache = {};
// The trace files captured in this page: a paint of one draws it as the reader's own, with no stored chip.
const FRESH_TRACE_FILES = new Set();
// A capture's one tab move: its files (one per kernel of a whole-file trace, and a block trace's two sides), only while
// the capture's own refresh runs (app.js refreshCapturedTraces). A paint started meanwhile may take it (updateWavePane),
// and nothing started later sees it: no Build, function switch or retried read ever opens the CUDA trace tab.
let captureMove = null, captureBuildEpoch = 0;
let traceStale = false;
let traceStaleWhy = null;   // Waveform.traceJoinWhy: a count change means re-run, a field change usually another generation
let traceStaleMode = false;  // the join was refused because the trace and the build on screen are of two build modes

// Probe subexprs have no part; a jump falls back to a clean part on the same line.
function partForSub(sid) {
  if (!traceJoinMap) return null;
  const p = traceJoinMap.subToPart[sid];
  if (p != null) return p;
  const s = TRACE && TRACE.subexprs ? TRACE.subexprs[sid] : null;
  if (!s || !DATA || !DATA.parts) return null;
  const i = DATA.parts.findIndex(pp => pp && pp.start_line === s.line);
  return i >= 0 ? i : null;
}
const VIRIDIS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
function viridis(t) {
  t = Math.max(0, Math.min(1, t));
  const x = t * (VIRIDIS.length - 1), i = Math.floor(x), f = x - i;
  const a = VIRIDIS[i], b = VIRIDIS[Math.min(i + 1, VIRIDIS.length - 1)];
  return "rgb(" + a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",") + ")";
}

// 3 = exact cubin symbol, 2 = a symbol-less row's exact name, 1 = its demangled base name (weak).
// A row's symbol is authoritative: an agreeing name with another symbol is a different build.
function traceMatchTier(row, fn) {
  if (!row || !fn) return 0;
  if (row.symbol) return row.symbol === fn ? 3 : 0;
  if (row.kernel === fn) return 2;
  if (row.kernel && row.kernel === fnBaseName(fn)) return 1;
  return 0;
}

// fn's catalog rows a trace of it can be: the loaded artifact's, else artifact-less legacy rows; traceJoin cannot tell
// two builds apart.
function tracePool(fn) {
  const all = ((TINDEX && TINDEX.kernels) || []).filter(k => traceMatchTier(k, fn) > 0);
  const exact = all.filter(localRow);
  return exact.length ? exact : all.filter(k => !(k.artifact_file || k.artifact));
}
// A trace the reader picked in the CUDA trace tab's Stored runs, else null. One of the build on screen is the trace
// (traceEntryFor); one of another build is drawn in the tab alone (paintPickedTrace). The pick lasts while its
// function and working state stay on screen (workingArtifactEpoch moves with a kernel, function or state change) and
// its row is one the picker lists, so entering or leaving a look judges it again; a fresh capture drops it
// (refreshCapturedTraces).
let tracePick = null;
const traceRowId = (k) => k.id || k.file;
function tracePicked(fn) {
  const p = tracePick;
  if (!p || p.fn !== fn || p.epoch !== workingArtifactEpoch) return null;
  return traceRunRows(fn).find(k => traceRowId(k) === p.id) || null;
}
// The rows the picker lists, oldest first: fn's own traces as the resolver owns them (rowFunc), a block trace by its
// SASS side (its CUDA side is drawn with it), and in a look only the look's build's.
function traceRunRows(fn) {
  const screen = traceScreenBuild();
  return tracePool(fn).filter(k => rowFunc(k) === fn &&
    !(k.block_trace && k.block_trace.side && k.block_trace.side !== "sass") && !traceHiddenByLook(k, screen));
}
// In a look, a capture of another build is not the look's: Stored runs and the empty state's picker both leave it out,
// so a pick never names a row tracePicked cannot show (the look's own capture showed instead)
function traceHiddenByLook(row, screen) {
  return !!(typeof LOOK !== "undefined" && LOOK && row.version_id && !traceFitsBuild(row, screen));
}
function traceEntryFor(fn) {
  if (!TINDEX) return null;
  const pool = tracePool(fn);
  if (!pool.length) return null;
  // the traces of the build on screen before newer ones of another build, first of all, so another build's block
  // trace never hides this build's plain one (a typeof guard: tests lift this bare)
  const screen = typeof traceScreenBuild === "function" ? traceScreenBuild() : null;
  const picked = typeof tracePicked === "function" ? tracePicked(fn) : null;
  if (picked && !traceOtherBuild(picked, screen)) return picked;
  const best = Math.max(...pool.map(k => traceMatchTier(k, fn)));
  let tier = pool.filter(k => traceMatchTier(k, fn) === best);
  const onScreen = screen ? tier.filter(k => traceFitsBuild(k, screen)) : [];
  if (onScreen.length) tier = onScreen;
  // A block trace stores both sides under this kernel's name; its values are the sass side's.
  const sassSide = tier.filter(
    k => k.block_trace && k.block_trace.side === "sass");
  if (sassSide.length) tier = sassSide;
  const pick = tier[tier.length - 1];
  // A base-name-only legacy row fits every template instantiation, and traceJoin cannot catch
  // the swap because they share a split: refuse unless exactly one function claims it.
  if (best === 1 && rowFunc(pick) !== fn) return null;
  return pick;
}

function loadedFuncs() { return Object.keys(COMPILE_FUNCTIONS); }

// One definition shared by the resolver and the empty-state list.
function localRow(row) {
  return row.artifact_file === loadTarget
    || row.artifact === (DATA && DATA.kernel);
}

function rowFunc(row) {
  const hits = loadedFuncs().map(f => [f, traceMatchTier(row, f)])
    .filter(x => x[1] > 0);
  if (!hits.length) return null;
  const best = Math.max(...hits.map(x => x[1]));
  const top = hits.filter(x => x[1] === best);
  return top.length === 1 ? top[0][0] : null;
}

// The empty state's list of the other stored CUDA traces, newest first and at most 50 (the catalog's own cap per
// function): every capture, so each version of a function is its own entry, never the function on
// screen, and a block trace by its SASS side (its CUDA side is drawn with it). `current` is a parameter so tests run
// it pure.
function traceAvailable(current) {
  const out = [], screen = typeof LOOK !== "undefined" && LOOK ? traceScreenBuild() : null;
  for (const row of ((TINDEX && TINDEX.kernels) || []).slice().reverse()) {
    if (!row || (row.block_trace && row.block_trace.side && row.block_trace.side !== "sass")) continue;
    // A capture from another artifact jumps there, even when a function here shares its name.
    const foreign = !!(row.artifact_file || row.artifact) && !localRow(row);
    const fn = foreign ? null : rowFunc(row);
    if (fn && (fn === current || traceHiddenByLook(row, screen))) continue;
    out.push({ label: fn ? fnLabel(fn) : (row.kernel || row.symbol || "?"),
               fn, artifact: foreign ? (row.artifact || row.artifact_file) : null,
               artifact_file: row.artifact_file, row });
    if (out.length === 50) break;
  }
  return out;
}

// /api/trace rows may name the kernel the source way; this view keys functions by cubin symbol.
// The function a fresh capture lands on: `prefer` (the one on screen) when the capture covers it, else the
// first row's. A press traces the kernel on screen; an agent's whole-file trace covers every kernel.
function freshTraceFunc(rows, prefer) {
  let first = null;
  for (const row of (rows || [])) {
    const fn = rowFunc(row);
    if (fn && prefer && fn === prefer) return fn;
    if (fn && !first) first = fn;
  }
  return first;
}

async function pickTraceTarget(entry) {
  if (!entry) return;
  // the capture picked, not that function's newest: its Stored runs then names it
  if (entry.fn && DATA && functionSection(entry.fn)) {
    if (entry.fn !== FUNC) selectFunc(entry.fn);
    if (entry.fn === FUNC && entry.row) pickTraceId(traceRowId(entry.row));
    return;
  }
  if (!entry.artifact_file) return;
  // a slice of this file is on screen without the capture's function: the size options, as a load showed them before
  // a reload of the file on screen reopened its slice
  if (entry.artifact_file === loadedFile && DATA && DATA.slice) {
    showMegaBanner(loadedFile, DATA.slice.total_bytes || 0);
    return;
  }
  if (await loadKernel(entry.artifact_file) === false) return;
  const fn = freshTraceFunc([entry.row]);
  if (fn && fn !== FUNC) selectFunc(fn);
  if (fn && fn === FUNC) pickTraceId(traceRowId(entry.row));
}

// The build on screen a CUDA trace is judged against: the looked version, else the working state (its active SASS
// patch's version when one is active). null while it is not known, a patch whose version is not catalogued included.
// An artifact with no cubin hash, by its loaded object: the build the catalog named for it when first asked, so a later
// alias move (another tab's or process's build, a capture of the file on disk) does not carry the artifact on screen
// along. A reload is a new object, asked again.
const SCREEN_PIN = new WeakMap();
function traceScreenBuild() {
  if (LOOK) return LOOK.vid || null;
  if (!loadedFile || !DATA) return null;
  // a view still waiting for its verified build (phase A) is no catalogued build yet
  if (typeof isPreVerifyArtifact === "function" && isPreVerifyArtifact(DATA)) return null;
  const cat = (typeof VINDEX !== "undefined" && VINDEX) || null;
  const al = (cat && cat.aliases) || {};
  const name = String(loadedFile).replace(/\.json$/, "");
  const patched = typeof ACTIVE_SASS_TARGET !== "undefined" && ACTIVE_SASS_TARGET > 0;
  const on = DATA.cubin_sha256;
  if (!on) {
    // no cubin hash (a pipeline build): noteShown never confirms it, so SHOWN is never this artifact's
    let base = SCREEN_PIN.get(DATA);
    if (!base) {
      base = al["current:" + name] || al[loadedFile] || null;
      if (!base) return null;
      SCREEN_PIN.set(DATA, base);
    }
    if (!patched) return base;
    const rec = typeof ACTIVE_SASS_META !== "undefined" && ACTIVE_SASS_META && ACTIVE_SASS_META.record;
    return (rec && rec.version_id) || al["patch:" + name + ":p" + ACTIVE_SASS_TARGET] || null;
  }
  const s = typeof SHOWN !== "undefined" ? SHOWN[loadedFile] : null;
  if (!s) return null;
  // SHOWN keeps the last state noteShown confirmed: a load that moved the working copy (Work from here, an undo, a
  // build) is not known until the catalog names its cubin, so it is null rather than the previous build. A patch
  // leaves DATA the base artifact, so the check holds with one active too.
  const d = ((cat && cat.versions) || []).find(v => v && v.id === s.version);
  if (!d || (d.hashes || {}).cubin_sha256 !== on) return null;
  if (patched) return s.patch_version || null;
  return s.version || null;
}
// Would loadTraceFor judge `fn`'s trace differently now: another build on screen, another trace catalog (its rows or
// its error), another row picked for it, or another verdict on that row (the catalog learned a version's lineage)?
function traceJudgedStale(fn) {
  const screen = traceScreenBuild();
  if (traceScreen !== screen) return true;
  if (typeof traceCatalogHeld !== "undefined" && traceCatalogJudged !== traceCatalogHeld) return true;
  const e = traceEntryFor(fn);
  if (traceRowFile !== ((e && e.file) || null)) return true;
  return !traceCatalogError && JSON.stringify(traceOtherBuild(e, screen)) !== JSON.stringify(traceOther);
}
// Did `row` run on build `vid`? Its own build, or a block trace on the build an inline-SASS version was applied to:
// the trace ran this source's own __sass__ blocks (docs/INLINE_SASS.md §15), which that version is made of.
function traceFitsBuild(row, vid) {
  if (!row || !row.version_id || !vid) return false;
  if (row.version_id === vid) return true;
  const d = row.block_trace && VINDEX ? (VINDEX.versions || []).find(v => v && v.id === vid) : null;
  const lin = (d && d.lineage) || {};
  return lin.kind === "inline-sass" && lin.parent_id === row.version_id;
}
// A trace that does not show its values on the build on screen: {version_id, state, unknown}, else null. In a look a
// row that names no build is another build's too. On the working copy a row that names no build, and a tutorial
// recording, stay visible (the recording labelled, updateWavePane's chip); with the working build not known, a trace
// of a known build is not shown as its values (`unknown`).
function traceOtherBuild(row, screen) {
  if (!row || traceFitsBuild(row, screen)) return null;
  if (LOOK) return { version_id: row.version_id || null, state: screen };
  if (!row.version_id || row.seeded) return null;
  return screen ? { version_id: row.version_id, state: screen }
    : { version_id: row.version_id, state: null, unknown: true };
}
let traceOther = null;      // traceOtherBuild of the row loadTraceFor judged
let traceScreen = null;     // the build on screen when loadTraceFor judged it
let traceRowFile = null;    // the catalog row loadTraceFor judged (its file)
let traceCatalogJudged = 0; // the trace catalog read loadTraceFor judged it against (traceCatalogHeld then)
let traceInFlight = null;   // {tok, p}: the newest loadTraceFor's trace read while it is out

async function loadTraceFor(fn) {
  const tok = ++traceTok;
  TRACE = null; traceJoinMap = null;
  traceStale = false; traceStaleWhy = null; traceStaleMode = false;
  traceNote = null; traceNoteWord = null; traceOther = null;
  traceScreen = traceScreenBuild();
  if (typeof traceCatalogHeld !== "undefined") traceCatalogJudged = traceCatalogHeld;
  const e = traceEntryFor(fn);
  traceRowFile = (e && e.file) || null;
  traceLoadError = traceCatalogError;
  if (traceCatalogError) return;
  if (!e) return;
  // Its values show only on the build it ran on: on another, updateWavePane says so and offers to switch to it.
  traceOther = traceOtherBuild(e, traceScreen);
  if (traceOther) return;
  // With a patch active, a parts trace describes the original compile and stays hidden. A block trace runs
  // this source's own __sass__ blocks (docs/INLINE_SASS.md §15), so it shows, with a note that probes move the schedule.
  if (!LOOK && ACTIVE_SASS_TARGET && !e.block_trace) {
    traceStale = true;
    traceLoadError = `value waveform hidden: this in-context trace belongs to ` +
      `the original compile, while active binary p${ACTIVE_SASS_TARGET} is on ` +
      `screen. Capture the immutable p${ACTIVE_SASS_TARGET} version in the ` +
      `cross-version view for exact active-binary values.`;
    return;
  }
  // a look at a block trace's build says it too
  if (e.block_trace) {
    const nb = Array.isArray(e.block_trace.blocks) ? e.block_trace.blocks.length : null;
    const p = !LOOK && ACTIVE_SASS_TARGET ? "p" + ACTIVE_SASS_TARGET : null;
    const ops = !!(e.block_trace.capture && e.block_trace.capture.ops);
    const what = `your __sass__ ${nb === 1 ? "block" : "blocks"}`;
    traceNoteWord = "block trace";
    traceNote = `The values ${what} produced` + (ops ? ", and every CUDA operation around them," : "") +
      ` from two builds of this source: one with the ${nb === 1 ? "block" : "blocks"}, one with each else. ` +
      `Every value is a store the probes add, which changes the schedule, so read it for values, not timing` +
      (p ? `, and not as ${p}'s exact bytes.` : ".");
  }
  // The cache holds the in-flight fetch so concurrent callers share it; a rejected fetch drops out so the next load retries.
  let pending = traceCache[e.file];
  if (!pending) {
    const p = pending = traceCache[e.file] = Promise.resolve(fetchJsonRetry("data/" + e.file))
      .then((json) => { coerceTrace(json); return json; });
    p.catch(() => { if (traceCache[e.file] === p) delete traceCache[e.file]; });
  }
  let t;
  // an updateWavePane meanwhile waits for this read, so the trace it lands is the one painted
  const flight = traceInFlight = { tok, p: pending, screen: traceScreen };
  try { t = await pending; }
  catch (err) {
    if (traceInFlight === flight) traceInFlight = null;
    if (tok === traceTok)
      traceLoadError = "the trace catalog lists " + e.file + " but fetching " +
        "it failed — re-run trace or reload the page";
    return;
  }
  if (traceInFlight === flight) traceInFlight = null;
  if (tok !== traceTok) return;
  // the build on screen became known or moved during the read: updateWavePane judges the trace again
  if (traceScreen !== traceScreenBuild()) return;
  const mainFile = DATA && DATA.files && DATA.files[0] ? DATA.files[0].path || null : null;
  // A trace joins only a build of its own mode (Waveform.traceModeSwitch). A trace of a verbatim build (verify "off")
  // joins that build's statements, each value the statement holding it; a line-split build's trace joins exactly, or
  // loosely only on a line-split build.
  const switched = Waveform.traceModeSwitch(t, DATA);
  let join = switched ? null
    : t.verbatim ? Waveform.traceJoinStatements(t, DATA.parts, t.source_file || mainFile)
    : Waveform.traceJoin(t, DATA && DATA.parts);
  // A block trace records only probes: the parts join never applies, so its rows render un-linked, on a build of its
  // own mode only, as every trace.
  if (!join && !switched) join = Waveform.blockTraceJoin(t, DATA && DATA.parts);
  // the loose joins take a line-split trace on a line-split build only: never past the mode rule's refusal, and never
  // on a verbatim build, one from before artifacts said so included (Waveform.isVerbatim)
  const looseJoins = !switched && !t.verbatim && !Waveform.isVerbatim(DATA);
  if (!join && looseJoins && t.source_file)
    // A target-scoped project trace: its split is finer than the artifact's; link exact matches only.
    join = Waveform.traceJoinLoose(t, DATA && DATA.parts, t.source_file);
  if (!join && looseJoins && typeof t.source === "string" && DATA && t.source === DATA.orig_source)
    // The tracer split statements the verified split kept whole; that is not a re-split.
    join = Waveform.traceJoinSameSource(t, DATA.parts, mainFile);
  if (!join) {
    traceStale = true;
    traceStaleWhy = Waveform.traceJoinWhy(t, DATA && DATA.parts, DATA);
    traceStaleMode = !!switched;
    return;
  }
  TRACE = t;
  // Legacy stored traces: normalize the per-lane iteration model before display.
  if (window.Waveform && Waveform.normalizeLaneIters) Waveform.normalizeLaneIters(t);
  traceJoinMap = join;
}

const tdiffCache = {};
// The catalog keeps one row per compute: pick the one computed from the trace on screen, else the newest legacy row.
function tdiffEntryFor(fn) {
  // Foreign rows go first, so they never hide this artifact's own.
  const mine = ((TINDEX && TINDEX.tdiffs) || []).filter(
    t => t && (!t.artifact || t.artifact === (DATA && DATA.kernel)));
  // A block trace records the source-level name; the function on screen is mangled for C++.
  const base = typeof fnBaseName === "function" ? fnBaseName(fn) : null;
  let pool = mine.filter(t => t.a === fn), byBase = false;
  if (!pool.length && base && base !== fn) { pool = mine.filter(t => t.a === base); byBase = true; }
  if (!pool.length) return null;
  const cur = traceEntryFor(fn);
  const linked = cur && pool.find(t => t.a_trace_id && t.a_trace_id === cur.id);
  if (linked) return linked;
  // A block trace's diff belongs to one capture; an older unlinked row could resurrect a deleted reference. A trace the
  // reader picked is drawn from its own capture, so only a diff that names it overlays it.
  if (cur && (cur.block_trace || (typeof tracePicked === "function" && tracePicked(fn)))) return null;
  // An unlinked row by base name fits every function of that name (template builds, or a file-local kernel of one
  // name in each file of a linked cubin), so as traceEntryFor it stands only when one loaded function has the name.
  if (byBase && loadedFuncs().filter(f => fnBaseName(f) === base).length !== 1) return null;
  // A row computed from another trace is that trace's diff (a compare writes one per pick).
  const legacy = pool.filter(t => !t.a_trace_id);
  return legacy.length ? legacy[legacy.length - 1] : null;
}
function traceKeptFirings(trace) {
  const capture = trace && trace.block_trace && trace.block_trace.capture;
  if (!capture || typeof capture !== "object") return null;
  if (Number.isSafeInteger(capture.iters) && capture.iters >= 1) return capture.iters;
  const model = capture.iteration_model;
  if (typeof model !== "string") return null;
  if (model.startsWith("last firing")) return 1;
  const first = /^first (\d+) firings/.exec(model);
  const count = first && Number(first[1]);
  return Number.isSafeInteger(count) && count > 1 ? count : null;
}

function tdiffPairingProblem(diff) {
  const a = traceKeptFirings(diff && diff.a_trace);
  const b = traceKeptFirings(diff && diff.b_trace);
  // Older captures that record neither model remain readable, as the backend's diff guard allows.
  if (a === null || b === null || a === b) return null;
  const words = count => count === 1 ? "last firing (iters 1)" : `first ${count} firings (iters ${count})`;
  return `A kept each point's ${words(a)} and B its ${words(b)}, so their records cannot be paired one ` +
    "for one: capture both with the same iters";
}

// The build modes of a stored diff's two traces, "verbatim" or "split", as the server's trace_diff judged them
// (trace_ops._trace_mode): the catalog row names a verbatim side (only when true, so a row that names either side was
// judged, and its other side is split), and each trace says its own mode, true or false, since traces said it.
// {a, b, note} when the two differ, in trace_ops._mixed_modes's words, else null: a verbatim build's trace records
// the plain split and a line-split build's keeps whole what that build kept whole, so a sub-expression only one side
// records is no change to the source.
function tdiffMixedModes(entry, diff) {
  const judged = !!entry && !!(entry.a_verbatim || entry.b_verbatim);
  const mode = (side) => {
    const t = diff && diff[side + "_trace"];
    if ((entry && entry[side + "_verbatim"]) || (t && t.verbatim === true)) return "verbatim";
    return judged || (t && t.verbatim === false) ? "split" : null;
  };
  const a = mode("a"), b = mode("b");
  if (!a || !b || a === b) return null;
  return { a, b, note:
    `A ran on a ${a} build and B on a ${b} build. A verbatim build (verify "off") keeps every statement whole and ` +
    "its trace records the plain split, while a line-split build's trace keeps whole what that build kept whole, " +
    "so a sub-expression only one side records is not a change to the source." };
}

async function loadTdiffFor(fn) {
  const catalog = TINDEX;
  const e = tdiffEntryFor(fn);
  if (!e) return null;
  const td = e.file in tdiffCache ? tdiffCache[e.file] : await fetchJsonRetry("data/" + e.file);
  const why = tdiffPairingProblem(td);
  if (why) {
    delete tdiffCache[e.file];
    const error = new Error(why);
    error.code = "iteration_models_differ";
    throw error;
  }
  if (TINDEX === catalog) tdiffCache[e.file] = td;
  return td;
}

// The waveform gets a validated tdiff (trace A + overlay), else the validated plain trace, else the note.
// The CUDA trace tab's Stored runs picker, in the words and groups of the other result tabs' (OutputPaneKtime
// runPickerHtml): the function's value traces of every build in the trace catalog, newest first, at most 50 (the
// catalog keeps 50 a kernel function), another build's marked by its version; a look lists only its own build's.
function paintTraceRuns(fn) {
  const el = document.getElementById("waveRuns"), K = window.OutputPaneKtime, OP = window.OutputPane;
  if (!el || !K || !K.runPickerHtml || !OP || !OP.goToHtml) return;
  const screen = traceScreenBuild(), on = tracePicked(fn) || traceEntryFor(fn);
  const other = (k) => (k.version_id && !traceFitsBuild(k, screen) ? OP.otherOfVid(k.version_id) : null);
  const rows = traceRunRows(fn).reverse().slice(0, 50);
  const entries = rows.map(k => ({ other: other(k), run: { run_id: traceRowId(k), created_at: k.created_at, gpu: k.gpu,
    seeded: k.seeded || null, headline: [k.records != null ? `${k.records} record${k.records === 1 ? "" : "s"}` : "", k.block_trace ? "block trace" : ""]
      .filter(Boolean).join(" · ") } }));
  el.innerHTML = K.runPickerHtml({ id: "waveRunSelect", cls: "op-waverun-select", label: "Stored runs",
    aria: "Choose a stored CUDA trace", entries, current: on ? traceRowId(on) : null })
    + OP.goToHtml(on && entries.find(e => e.run.run_id === traceRowId(on))?.other, el);
}
// The capture `id` of the function on screen as the tab's pick (Stored runs, the empty state's picker). The row the
// tab shows by default is no pick, so a later capture still takes the tab.
function pickTraceId(id) {
  if (!id || !FUNC) return;
  tracePick = null;
  const def = traceEntryFor(FUNC);
  if (!def || traceRowId(def) !== id)
    tracePick = { fn: FUNC, id, epoch: workingArtifactEpoch, look: LOOK?.vid || null };
  updateWavePane(FUNC, { reveal: false });
}
if (typeof document !== "undefined")
  document.addEventListener("change", (e) => {
    if (e.target.matches && e.target.matches("#waveRunSelect") && e.target.value) pickTraceId(e.target.value);
  });
// A picked trace of another build: its own waveform and values in the tab, joined to no part of the build on screen,
// so its rows link to no source line. Clear the active trace until the pick belongs to this build.
async function paintPickedTrace(fn, row, tok, WavePane) {
  let t;
  try {
    t = await (traceCache[row.file] || (traceCache[row.file] = Promise.resolve(fetchJsonRetry("data/" + row.file))
      .then((json) => { coerceTrace(json); return json; })));
  } catch (err) {
    delete traceCache[row.file];
    if (fn === FUNC && tok === waveTok) WavePane.setData(null, null, null, { error: "fetching " + row.file + " failed — reload the page" });
    return;
  }
  if (fn !== FUNC || tok !== waveTok) return;
  TRACE = null; traceJoinMap = null; traceRowFile = null;
  traceStale = false; traceStaleWhy = null; traceStaleMode = false;      // nor what the trace of the build on screen said of itself
  onTraceReady();
  if (window.Waveform && Waveform.normalizeLaneIters) Waveform.normalizeLaneIters(t);
  WavePane.setData(t, null, null, {
    provenance: { picked: true, other_build: true, version_id: row.version_id, state: traceScreenBuild(),
                  created_at: row.created_at || null, id: row.id || null, seeded: row.seeded || null,
                  kernel: row.kernel || null, side: (row.block_trace && row.block_trace.side) || null },
    noteWord: "not linked to this source",
    note: "This trace ran on another build (" + row.version_id + "). Its rows do not link to the source on screen." });
}
async function updateWavePane(fn, opts) {
  const move = opts && "move" in opts ? opts.move : captureMove;
  const WavePane = window.OutputPane
    ? { setData: window.OutputPane.showTrace } : null;
  if (!WavePane) return;
  // another function's late call paints nothing and cancels nothing: it never re-judges this function's trace
  if (fn !== FUNC) return;
  const tok = ++waveTok;
  // (typeof guards: tests lift this function bare)
  if (typeof paintTraceRuns === "function") paintTraceRuns(fn);
  const picked = typeof tracePicked === "function" ? tracePicked(fn) : null;
  if (picked && traceOtherBuild(picked, traceScreenBuild())) return paintPickedTrace(fn, picked, tok, WavePane);
  // A trace read still out for the build on screen (another caller's, or a re-judge): the trace it lands is the one
  // painted, so it is waited for, never painted over by an older load's continuation; a read judged for another
  // build is not waited for, the re-judge below supersedes it (typeof guards: tests lift this function bare).
  let landed = false;
  for (let f; typeof traceInFlight !== "undefined" && (f = traceInFlight) && f.tok === traceTok &&
       f.screen === traceScreenBuild(); ) {
    try { await f.p; } catch (err) { /* loadTraceFor keeps the reason */ }
    if (traceInFlight === f) traceInFlight = null;
    if (fn !== FUNC || tok !== waveTok) return;
    landed = true;
  }
  // The build on screen moved since loadTraceFor judged the trace (the working state became known, or moved), or the
  // catalog now picks another row or gives another verdict (a version's lineage arrived): judged again.
  if (typeof traceJudgedStale === "function" && traceJudgedStale(fn)) {
    await loadTraceFor(fn);
    if (fn !== FUNC || tok !== waveTok) return;
    landed = true;
  }
  if (landed) onTraceReady();
  // another build's trace: its values stay hidden, and the tab offers that build
  if (typeof traceOther !== "undefined" && traceOther) {
    WavePane.setData(null, null, null, { otherBuild: Object.assign({}, traceOther) });
    return;
  }
  let td = null, diffError = null, pairingError = null;
  // the diff is judged against the rows it was read for: a trace judged or a catalog row picked meanwhile owns the
  // next paint, so this one stops
  const judged = typeof traceTok !== "undefined" ? traceTok : null, te0 = tdiffEntryFor(fn);
  try { td = await loadTdiffFor(fn); }
  catch (err) {
    if (err && err.code === "iteration_models_differ")
      pairingError = "stored trace diff is unavailable: " + err.message;
    else diffError = "trace diff fetch failed — reload the page";
  }
  if (fn !== FUNC || tok !== waveTok) return;
  // a trace judged or a catalog row picked meanwhile: this paint starts over, so the pane is never left unpainted
  if ((typeof traceTok !== "undefined" && traceTok !== judged) || tdiffEntryFor(fn) !== te0)
    return updateWavePane(fn, { ...opts, move });
  const error = traceLoadError || diffError;
  const row = traceEntryFor(fn);
  // A stored diff paints in place of the trace only when its A side is the trace judged above: one linked to that
  // row, or one that names no trace whose A side ran on the build on screen (a legacy diff of a legacy trace too).
  const te = td && td.a_trace ? tdiffEntryFor(fn) : null;
  const av = te ? td.a_trace.version_id || te.version_id || null : null;
  const fits = !!te && (te.a_trace_id ? !!row && te.a_trace_id === row.id
    : av ? typeof traceFitsBuild === "function" &&
           traceFitsBuild({ version_id: av, block_trace: td.a_trace.block_trace || null }, traceScreen)
    : !(row && row.version_id));
  // A diff linked to the judged row has that row's capture as its A side, so the join judged for it holds too: a
  // block trace that also records the CUDA operations joins only that way, and without it the pane dropped the diff
  // and showed the SASS side alone.
  // a trace of a verbatim build joins by statement only, which the judged join below holds; a trace of the other mode
  // joins nothing, not even as a block trace's un-linked rows
  const tdSwitched = fits && Waveform.traceModeSwitch(td.a_trace, DATA);
  const tdJoin = fits
    ? ((!td.a_trace.verbatim && !tdSwitched && Waveform.traceJoin(td.a_trace, DATA && DATA.parts))
       || (!tdSwitched && Waveform.blockTraceJoin(td.a_trace, DATA && DATA.parts))
       || (te.a_trace_id && TRACE && traceJoinMap && typeof traceRowFile !== "undefined" && traceRowFile === row.file
           ? traceJoinMap : null))
    : null;
  const note = { ...(traceNote ? {note: traceNote, noteWord: traceNoteWord} : {}) };
  if (pairingError) note.note = [note.note, pairingError].filter(Boolean).join(" ");
  if (row) note.provenance = { seeded: row.seeded || null, created_at: row.created_at || null,
                               fresh: FRESH_TRACE_FILES.has(row.file), id: row.id || null,
                               kernel: row.kernel || null,
                               side: (row.block_trace && row.block_trace.side) || null,
                               ...(typeof tracePicked === "function" && tracePicked(fn) ? { picked: true } : {}) };
  // A tutorial recording of another build is shown, labelled. Guarded: tests lift this function without the state map.
  const st = typeof traceScreenBuild === "function" ? traceScreenBuild()
    : typeof shownState === "function" && typeof loadedFile !== "undefined" ? shownState(loadedFile) : null;
  if (row && st && row.version_id &&
      (typeof traceFitsBuild === "function" ? !traceFitsBuild(row, st) : row.version_id !== st) &&
      !(typeof LOOK !== "undefined" && LOOK))
    note.provenance = Object.assign(note.provenance || {}, { other_build: true,
      version_id: row.version_id, state: st });
  // the build on screen is not known yet (a rebuild's version row is out): traceJudgedStale paints again when it is
  else if (row && !st && row.version_id && !(typeof LOOK !== "undefined" && LOOK))
    note.provenance.screen_unknown = true;
  // The first paint of the capture's that shows its values takes the move, whichever paint that is (the capture's own,
  // or one that superseded it), and spends it in the same step: showTrace moves the tab for `reveal: true` whatever
  // trace object it shows. A paint that hides the values, or one told not to move (refreshTraces when the capture is
  // not of this function), leaves it.
  note.reveal = !!move && move.buildEpoch === captureBuildEpoch && !error && !!row &&
    !!(tdJoin || (TRACE && traceJoinMap)) && opts?.reveal !== false &&
    move.has(row.file);
  if (note.reveal) move.clear();
  if (error)
    // a look or an active patch: the stored trace is another build's (a chip on the tab, not an error block)
    WavePane.setData(null, null, null, { error, otherState: traceStale && error === traceLoadError });
  else if (tdJoin) {
    // a diff of two build modes says so beside its values, naming B's mode, as the server's trace_diff does
    const mixed = tdiffMixedModes(te, td);
    const tdNote = mixed ? { ...note, mixedModes: mixed } : note;
    WavePane.setData(td.a_trace, td, (sid) => tdJoin.subToPart[sid],
                     tdJoin.loose ? { ...tdNote, partial: { linked: tdJoin.linked, total: tdJoin.total,
                                                            sameSource: !!tdJoin.sameSource } } : tdNote);
  }
  else if (TRACE && traceJoinMap)
    WavePane.setData(TRACE, null, (sid) => traceJoinMap.subToPart[sid],
                     traceJoinMap.loose
                       ? { ...note, partial: { linked: traceJoinMap.linked,
                                               total: traceJoinMap.total,
                                               sameSource: !!traceJoinMap.sameSource } }
                       : note);
  // no trace catalog has landed yet (the boot's read waits behind any kernel's build or delete): the tab says it is
  // loading, never "No CUDA trace", and the Overview draws no card it would drop if none is stored (traceCatalogLanded
  // paints again)
  else if (!TINDEX && typeof traceCatalogHeld !== "undefined" && !traceCatalogHeld)
    WavePane.setData(null, null, null, { loading: true, noCatalog: true });
  else
    WavePane.setData(null, null, null, { stale: traceStale,
      staleWhy: traceStaleWhy, modeSwitch: traceStale && traceStaleMode,
      error: traceLoadError,
      available: traceAvailable(fn), onPick: pickTraceTarget });
}

const wrapRegs = (s) => s.replace(/\b(UR\d+|UP\d+|R\d+|P\d+)\b/g, '<span class="reg" data-reg="$1">$1</span>');
function regSortKey(r) {
  const m = /^(UR|UP|R|P)(\d+)$/.exec(r);
  return m ? { R: 0, UR: 1, P: 2, UP: 3 }[m[1]] * 10000 + (+m[2]) : 99999;
}
