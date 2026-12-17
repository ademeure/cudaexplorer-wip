"use strict";
// The H5 explorer pane: browse .h5/.pt files server-side (serve/h5_ops.py, h5x.py). A listing the serve refuses
// shows the serve's own reason. Ops take absolute server paths, and a truncated listing says so. setRoot(<artifact>) scopes the listing to that artifact's workdir.

(function () {
  const esc = Panes.esc;
  const body = $("h5Body"), ctl = $("h5Ctl");
  if (!body || !$("h5Pane")) return;

  const L = window.H5ViewList;
  const W = window.H5ViewH5Web;
  const D = window.H5ViewDiff;

  Panes.registerPane("h5", { title: "H5", el: $("h5Pane"),
    weight: 2.2, order: 41, zone: "bottom", defaultVisible: false,
    minWidth: 300 });

  let AVAIL;                // undefined probing · false absent · true ok
  let WHY = "";             // when AVAIL === false
  let WHY_QUIET = false;    // WHY is a read a visitor's preview does not hold: the quiet line says it (preview.js)
  let FILES = [];           // h5_list entries, newest first
  let TRUNC = false;        // h5_list hit its cap: the listing is INCOMPLETE
  let ROOT = null;          // subject scope: an artifact workdir, or null
  let FUNC = null;          // the kernel (function) on screen: its runs lead
  let SUBJ = { project: null, target: null };   // its KSubject coordinates
  let SCOPED_LISTING = false;   // the rows on screen ARE the subject's own
  let LISTED = false;       // a listing already ran: the pane is not lazy now
  let FILE = null;          // selected ABSOLUTE file/dir path
  let META = null;          // h5_meta payload for FILE
  let DS = null;            // selected dataset key
  let WANT = null;          // the view role the reader picked, carried from buffer to buffer (renderDatasets)
  let TAB = null;           // h5web | slice | stats | diff; null until the pane first shows (firstTab)
  let VIEW_ONLY = false;
  // The slice's first window: enough values to fill an expanded viewer.
  const SL_COUNT = 512, GRID_ROWS = 128;
  // h5_slice's cap on the values one window holds, and the most columns the grid draws
  const SLICE_CAP = 65536, GRID_MAXC = 512;
  let SL = { offset: 0, count: SL_COUNT };
  // [rows, cols] for the 2-D view (docs/OUTPUT_PANE.md), or null for the flat list.
  let GRID = { shape: null, rows: GRID_ROWS, seeded: null };
  // bpath: the B side lives in another file (h5_diff path_b); null = same file.
  // atol / rtol: the reader's own for this file's A (typed: file path + A key -> {atol, rtol}, so a new file has none
  // and the same file keeps its own; the newest TYPED_MAX are kept), else A's buffer's tolerance from the run file
  // (tolFrom names the buffer), else these defaults.
  const DIFF_ATOL = "1e-8", DIFF_RTOL = "1e-5", TYPED_MAX = 64;
  let DIFF = { a: null, b: null, bpath: null, atol: DIFF_ATOL, rtol: DIFF_RTOL,
               worst_k: 16, tolFrom: null, reference: "b", typed: new Map() };
  let BMETA = null;         // h5_meta payload for DIFF.bpath (lazy)
  const VIEWS = Panes.latest();   // the latest view read wins (one purpose for every tab's render)
  // The list leads with the state on screen (the look's, else the working state). STATE_INFO maps a run id to
  // {match, vid} (runs_ops._state_match); null when not known, and then the kernel's runs lead.
  let LOOK = null, SUBJFILE = null;
  let WORKS = { file: null, state: null };
  let STATE_INFO = null;
  let STATE_FOR = null;     // the state STATE_INFO was read for
  let RAN = null;           // {key: ROOT + FUNC, n, more}: the kernel's stored sassruns, so an empty listing can say it ran
  let SHOW_ALL = false;     // the reader opened "show all": it stays open
  let CARD_OPEN = false;    // the reader opened File Details: a repaint keeps it open
  let FOLLOW = null;        // {path, fn, st}: a run that landed, or a state's (st), while the pane was hidden or
                            // listing, opened next
  let MOVED_TO = null;      // the working state a move went to, until its runs are read (followState)

  const base = (p) => String(p || "").split("/").pop();
  const absOf = (f) =>                       // listing entry -> absolute path
    (f.root ? String(f.root).replace(/\/+$/, "") + "/" : "") + f.path;
  const listBody = () => (ROOT ? { root: ROOT } : {});
  const relist = (force) => { LISTED = true; return init(force, listBody()); };

  /**
   * Sends a POST request to `/api/<op>` for the H5 explorer.
   * @param {string} op API endpoint name.
   * @param {Object=} req Request payload.
   * @param {AbortSignal=} signal Optional abort signal.
   * @returns {Promise<Object>}
   */
  async function api(op, req, signal) {
    // a visitor's preview reads a file's metadata with nothing paged home from KernelBox (preview.js READ_VALUES)
    if (op === "h5_meta" && Panes.preview()) req = Object.assign({}, req, { fetch: false });
    const t = await Panes.httpPost("api/" + op, req || {}, { signal });
    if (!t.sent) return { ok: false, error: "server unreachable" };
    const p = t.json;
    if (p && typeof p === "object") {
      p.__status = t.status;
      if (p.ok === false && !p.error) p.error = "HTTP " + t.status;
      return p;
    }
    // A 502/503/504 is the gateway, not the serve: "malformed response" sent a reader hunting a parser bug.
    if (t.status >= 502 && t.status <= 504)
      return { ok: false, error: "the server restarted or the proxy timed "
               + "out during this request (HTTP " + t.status + ") — retry" };
    return { ok: false,
             error: "malformed response (HTTP " + t.status + ")" };
  }

  const dsOf = (key) =>
    ((META && META.datasets) || []).find(d => d.key === key) || null;
  // what a dataset's values are: h5_meta's display names a 16-bit float shown as float32, a bitfield shown as
  // unsigned integers and a type no viewer draws, whose bytes show in hex (h5display.py); else the stored dtype
  const dtypeOf = (d) => (d && d.display && d.display.dtype) || (d && d.dtype) || "";
  const rawBytes = (d) => !!(d && d.display && d.display.as === "hex");
  // a 16-bit float's value as the float32 H5Web shows it (its Exact notation): the reply's 9 digits name that float32
  const f32Text = (x) => Number.isFinite(x) ? String(Math.fround(x)) : vFmt(x, true);
  const shapeStr = (s) => Array.isArray(s) ? "[" + s.join("×") + "]" : "";

  // The backend probe starts on the pane's first reveal (init), so its clock starts there too, never at page load.
  let backendStartedAt = null, fileStartedAt = performance.now();

  function syncParts() {
    const h = {
      FILES, TRUNC, ROOT, FUNC, SUBJ, SCOPED_LISTING, FILE, META, DS, WANT, TAB, VIEW_ONLY,
      SL, GRID, DIFF, BMETA, VIEWS, LOOK, SUBJFILE, WORKS, STATE_INFO, STATE_FOR, RAN,
      SHOW_ALL, CARD_OPEN, fileStartedAt,
      SL_COUNT, GRID_ROWS, SLICE_CAP, GRID_MAXC, DIFF_ATOL, DIFF_RTOL, TYPED_MAX,
      body, esc, base, absOf, api, dsOf, dtypeOf, rawBytes, f32Text, shapeStr,
      shownChip: D.shownChip, bufferGroups: L.bufferGroups,
      fetchRaw: D.fetchRaw, followH5Web: L.followH5Web, focusBack: L.focusBack,
      getLastFocus: L.getLastFocus, getFocusAt: L.getFocusAt,
      pickFile, followRun, renderTabs: L.renderTabs, renderView,
      onShowAll: (v) => { SHOW_ALL = v; syncParts(); },
      onCardOpen: (v) => { CARD_OPEN = v; syncParts(); },
      onPickDs: (key, want, fromH5w) => {
        DS = key; WANT = want;
        if (fromH5w) L.setH5wMoved(key);
        syncParts();
      },
      onWant: (w) => { WANT = w; },
      onTabPick: (t) => { TAB = t; syncParts(); },
      onViewOnly: setViewOnly,
      onBmeta: (b) => { BMETA = b; syncParts(); },
    };
    L.bind(h);
    W.bind(h);
    D.bind(h);
  }
  syncParts();

  function render() {
    syncParts();
    if (ctl) {
      ctl.innerHTML = `<button type="button" class="se-btn" id="h5Refresh" ` +
        `title="List this kernel's .h5 files again" data-tip="help">` +
        `refresh</button>`;
      const rb = $("h5Refresh");
      if (rb) rb.onclick = () => relist(true);
    }
    if (AVAIL !== true) W.unmountH5Web();          // the body below replaces its frames
    // what the next run saves lives in the open run's line; it waits in its park while the body is rebuilt
    const save = $("h5Save"), park = document.querySelector("#h5Pane > .h5s-park");
    if (save && park && save.parentElement !== park) park.appendChild(save);
    if (AVAIL === undefined) {
      // the chip stays parked until the listing answers, so it draws once, in the line it joins, and never first at
      // the body's left over the probe's words
      body.innerHTML = `<div class="h5-empty">${backendStartedAt == null ? "the H5 Explorer loads when this pane first opens"
        : KElapsed.wait("probing the H5 backend…", backendStartedAt)}</div>`;
      return;
    }
    if (AVAIL === false) {
      body.innerHTML = `<div class="h5-empty">${WHY_QUIET ? KPreview.quietHtml() : esc(WHY)}</div>`;
      if (save) body.prepend(save);
      return;
    }
    // The viewer is the main thing. The open file's one line on top; the buffers and the runs in a
    // narrow column on the left; the viewer, its header and its switches take the rest.
    body.innerHTML =
      `<div class="h5-head"><div class="h5-card" id="h5Card"></div></div>` +
      `<div class="h5-main"><div class="h5-left"><div class="h5-datasets" id="h5Datasets"></div>` +
      `<div class="h5-files" id="h5Files"></div></div>` +
      `<div class="h5-right"><div class="h5-tabs" id="h5Tabs"></div>` +
      `<div class="h5-view" id="h5View"></div></div></div>`;
    // at the right end of the open run's line, wrapping under it when the pane is narrow
    if (save) body.querySelector(".h5-head").appendChild(save);
    L.renderFiles();
    L.renderCard();
    L.renderDatasets();
    L.renderTabs();
    renderView();
  }

  // Expand Viewer gives the viewer the whole pane and the pane the whole screen; Back undoes both, the
  // screen only when the expand took it.
  let MAXED_BY_EXPAND = false;
  function setViewOnly(on) {
    VIEW_ONLY = on;
    syncParts();
    $("h5Pane").classList.toggle("h5-view-only", on);
    const lay = Panes.layout ? Panes.layout() : null, maxed = !!(lay && lay.focused === "h5");
    if (on && !maxed && Panes.focusPane) { MAXED_BY_EXPAND = true; Panes.focusPane("h5"); }
    else if (!on && MAXED_BY_EXPAND) { MAXED_BY_EXPAND = false; if (maxed) Panes.focusPane(null); }
    const m = L.focusMark();
    L.renderTabs();
    L.focusBack(m);
    window.dispatchEvent(new Event("resize"));
  }
  function renderView() {
    syncParts();
    const el = $("h5View");
    if (!el) return;
    // a file row whose description is on its way: H5Web's frame waits for the file's dataset (pickFile)
    if (TAB === "h5web" && !DS && FILE && !META && W.holdH5Web(el)) return;
    // H5Web's frame goes with its tab, so the file's bytes it was handed go with it
    if (TAB !== "h5web" || !DS) W.unmountH5Web();
    if (TAB === null && DS) { TAB = L.firstTab(); syncParts(); }
    if (!DS) {
      // a file that cannot be read says why here, where there is room: a run's file the serve pruned in H5Store's words
      const gone = META && META.ok === false && META.__status === 404 && typeof H5Store !== "undefined";
      el.innerHTML = !FILE ? "" : META && META.ok === false
        ? `<div class="h5-empty">${esc(gone ? H5Store.GONE : "Could not read this file: " + (META.error || "unknown error"))}</div>`
        : `<div class="h5-empty">pick a buffer on the left</div>`;
      return;
    }
    if (TAB === "slice") D.renderSlice(el);
    else if (TAB === "stats") D.renderStats(el);
    else if (TAB === "h5web") W.renderH5Web(el);
    else D.renderDiff(el);
  }

  /**
   * Opens the HDF5 file at `path`, fetches its metadata, and renders the pane.
   * @param {string} path Server path to the HDF5 file.
   * @param {string=} preferKey Optional preferred dataset key to select first.
   * @returns {Promise<void>}
   */
  async function pickFile(path, preferKey) {
    FOLLOW = null; MOVED_TO = null;   // a pick, not a run held for the reveal or a state move's follow, owns the pane
    OPENS.cancel(); W.dropNextH5Web();       // a follow already reading its file never lands over the pick (followRun)
    fileStartedAt = performance.now(); FILE = path; META = null; DS = null; SL.offset = 0;
    DIFF.a = DIFF.b = null; DIFF.bpath = null; BMETA = null;
    syncParts();
    const v = VIEWS.begin();
    L.renderFiles(); L.renderCard(); L.renderDatasets(); L.renderTabs(); renderView();
    const p = await api("h5_meta", { path }, v.signal);
    if (!v.live() || FILE !== path) return;
    META = p;
    syncParts();
    if (META.ok && !L.suiteCases()) DS = firstDs(META, preferKey);
    syncParts();
    L.renderFiles(); L.renderCard(); L.renderDatasets(); L.renderTabs(); renderView();
  }
  // The dataset a file opens at: prefer when it has it, else GPU zero's first output, else its first dataset.
  // An output buffer's first view: its |Δ| when the file holds one (a compare or an expected check), which says where
  // the values differ, else its values. A |Δ| that is zero everywhere (identical: serve/run_h5.py) says
  // nothing the values do not, and one over fewer values than the buffer's (the reference's window, once an open paged
  // the values home whole) says less, so both open on the values.
  function viewOf(b) {
    const n = (d) => (d && Array.isArray(d.shape) ? d.shape.reduce((a, x) => a * x, 1) : null);
    const out = b.roles.find(d => d.role === "out"), abs = b.roles.find(d => d.role === "diff_abs");
    return (abs && abs.identical !== 1 && (!out || n(abs) === n(out)) ? abs : out) || b.roles[0];
  }
  function firstDs(meta, prefer) {
    const ds = meta.datasets || [];
    if (prefer && ds.some(d => d.key === prefer)) return prefer;
    // the buffers column's first row, so the open buffer is the one at its top
    const top = L.rowGroups(meta).outputs[0];
    if (top) return viewOf(top).key;
    const isOut = (d) => d.role === "out" || d.role === "got";
    return (ds.find(d => isOut(d) && d.gpu == null) || ds.find(isOut) || ds[0] || {}).key || null;
  }

  // The latest listing wins: a late reply never paints over a newer one nor marks an older run "latest".
  const LISTS = Panes.latest();
  async function init(force, req) {
    const scope = ROOT, ls = LISTS.begin();
    if (force || AVAIL === undefined) { backendStartedAt = performance.now(); AVAIL = undefined; render(); }
    const st = await Panes.probeStatus();
    if (scope !== ROOT || !ls.live()) return;           // superseded
    if (!st) {
      AVAIL = false;
      WHY = "the H5 Explorer needs the serve, which has not answered — reload " +
        "the page once it runs.";
      WHY_QUIET = false;
      render();
      return;
    }
    let scopedListing = !!(req && req.root);
    // A restored pane can get status before the subject. The preview only lists the demo kernel.
    // LISTED is already set, so setRoot will list it when the subject is ready.
    if (!scopedListing && Panes.preview()) return;
    let p = await api("h5_list", req || {}, ls.signal);
    if (scope !== ROOT || !ls.live()) return;           // superseded
    // Only a live workspace can fall back to every root on a "no such directory" 404.
    if (scopedListing && p.ok === false && p.__status === 404 && !Panes.preview()) {
      p = await api("h5_list", {}, ls.signal);
      if (scope !== ROOT || !ls.live()) return;         // superseded
      scopedListing = false;         // the broadened list is NOT the subject's
    }
    if (!p.ok) {
      AVAIL = false;
      WHY = "H5 file listing failed: " + (p.error || "unknown error");
      WHY_QUIET = Panes.preview() && KPreview.refused(p);
      render();
      return;
    }
    AVAIL = true;
    // The server sorts by (root, path), burying the newest run; the sort is stable.
    SCOPED_LISTING = scopedListing;
    FILES = (Array.isArray(p.entries) ? p.entries
      : Array.isArray(p.files) ? p.files : [])
      .slice().sort((a, b) => (+b.mtime || 0) - (+a.mtime || 0));
    TRUNC = !!p.truncated;
    render();
    loadState();
    // a run that landed while this listing was read opens now
    const f = FOLLOW;
    if (f && paneShown()) { FOLLOW = null; if (followable(f)) followRun(f.path, f.st); }
  }

  // Two hermetic runs reads: this state's runs, and every sassrun of the target for the "other build" label.
  const STATES = Panes.latest(), RANS = Panes.latest();   // the latest of each read wins
  // How many sassruns the kernel stored, read only for an empty listing: "ran, stored no .h5" is not "never ran".
  // Only a sassrun writes a .h5, so a ktime, profile or trace run is never counted as one that stored none.
  // The runs listing also holds the failure journal's refused tries (rf_ rows, serve/failed_runs.py), which stored
  // nothing and are no recorded run, so its `total` would count them: count the stored rows of one page.
  // The most rows one page of the runs op holds; past it the count says "N+". The journal keeps at most 200 tries
  // (failed_runs.py KEEP), so a full page holds at least 800 stored rows and "N+" is a true floor.
  const RAN_PAGE = 1000;
  async function loadRan() {
    const ask = RANS.begin(), root = ROOT, fn = FUNC || "";
    if (!root || !SCOPED_LISTING || AVAIL !== true || FILES.length) return;
    const body = { name: root, kind: "sassrun", format: "json", limit: RAN_PAGE };
    if (fn) body.function = fn;
    const p = await api("runs", body, ask.signal);
    if (!ask.live() || root !== ROOT || fn !== (FUNC || "")) return;
    const key = root + "\u0000" + fn, was = RAN && RAN.key === key ? RAN.n + (RAN.more ? "+" : "") : "0";
    const rows = p.ok === true && Array.isArray(p.rows) ? p.rows : [];
    const n = rows.filter((r) => r && typeof r.run_id === "string" && !r.run_id.startsWith("rf_")).length;
    RAN = { key, n, more: n > 0 && p.next_offset != null };
    syncParts();
    // repaint on any change, so a count that drops to none takes the "stored none" line back down too
    if (RAN.n + (RAN.more ? "+" : "") !== was && !FILES.length) L.renderFiles();
  }
  async function loadState() {
    loadRan();
    const ask = STATES.begin(), st = L.stateNow(), root = ROOT, fn = FUNC;
    if (!st || !root || !SCOPED_LISTING || AVAIL !== true) {
      if (STATE_INFO !== null) {
        STATE_INFO = null; STATE_FOR = null; syncParts();
        L.renderFiles(); L.renderCard();
      }
      return;
    }
    const got = await readState(st, root, fn);
    if (!ask.live() || st !== L.stateNow() || root !== ROOT || fn !== FUNC) return;
    STATE_INFO = got.info;
    STATE_FOR = got.info ? st : null;
    syncParts();
    // a move to a state with its own run file opens it, and the list and card are painted with it (followRun)
    if (MOVED_TO === st) { MOVED_TO = null; if (got.info && followState(st)) return; }
    L.renderFiles();
    L.renderCard();
  }
  // Which runs measured state st: {info} by run id, or {info: null} when the read failed.
  async function readState(st, root, fn) {
    const body = { name: root, kind: "sassrun", format: "json", limit: 1000 };
    if (fn) body.function = fn;
    const [mine, all] = await Promise.all([
      api("runs", Object.assign({ version_id: st }, body)),
      api("runs", { name: root, kind: "sassrun", format: "json", limit: 1000 })]);
    if (!mine || mine.ok !== true || !Array.isArray(mine.rows)) return { info: null };
    const info = {};
    ((all && all.ok === true && Array.isArray(all.rows)) ? all.rows : []).forEach(r => {
      if (r && r.run_id) info[r.run_id] = { match: null, vid: r.measured_version_id || r.version_id || null };
    });
    mine.rows.forEach(r => {
      if (r && r.run_id && r.state_match)
        info[r.run_id] = { match: r.state_match, vid: st };
    });
    return { info };
  }

  render();
  // Lazy: probe and list on the first reveal, never at page load.
  Panes.onFirstReveal($("h5Pane"), () => relist(false));
  // The latest open wins, so an open that a newer one replaced never picks its file over the newer one's.
  const OPENS = Panes.latest();
  // Revealing the pane starts its first listing, which can supersede the open's own: list again until one
  // lands (an absent backend or a failure answers false). An open that a newer one replaced stops relisting, or two
  // opens would keep superseding each other's listings. Answers whether this open is still the newest.
  async function relistLanded(op) {
    await relist(true);
    for (let i = 0; i < 3 && AVAIL === undefined && op.live(); i++) await relist(true);
    return op.live();
  }

  /**
   * Reveals the H5 pane and opens the file at `path`.
   * @param {string} path Server path to open.
   * @returns {Promise<void>}
   */
  async function openPath(path) {
    const op = OPENS.begin();
    FOLLOW = null; MOVED_TO = null;   // this open, not a run held for the reveal or a state move, owns the pane
    if (Panes.setPaneVisible) Panes.setPaneVisible("h5", true);
    if (!(await relistLanded(op))) return;
    if (AVAIL === true && path) pickFile(path);
  }
  // Opens a run's .h5 and keeps the same tensor selected by name (docs/HEAD_READBACK.md). auto reveals the pane once.
  let AUTO_REVEALED = false;   // an auto call revealed the pane already
  let RUN_TABBED = false;      // an openRun already forced the H5Web tab
  const paneShown = () => {
    const lay = Panes.layout ? Panes.layout() : null;
    const p = lay && Array.isArray(lay.panes)
      ? lay.panes.find(x => x.id === "h5") : null;
    return p ? !!p.visible : true;
  };

  /**
   * Opens a run's `.h5` file while preserving the currently selected dataset by name.
   * @param {string} path Server path of the run's `.h5` file.
   * @param {boolean=} auto Whether this open is automatic (reveals the pane at most once).
   * @returns {Promise<void>}
   */
  async function openRun(path, auto) {
    if (!path) return;
    if (auto && AUTO_REVEALED && !paneShown()) return;
    const op = OPENS.begin();
    // Scrape before relist(true): the re-render replaces the pane's DOM.
    const keep = (TAB === "h5web" && W.h5webSelection()) || DS || null;
    if (auto) AUTO_REVEALED = true;
    FOLLOW = null; MOVED_TO = null;   // this open, not a run held for the reveal or a state move, owns the pane
    if (Panes.setPaneVisible) Panes.setPaneVisible("h5", true);
    // A same-path rewrite must refetch the bytes.
    W.H5W.buf = null; W.H5W.bufFor = null;
    W.unmountH5Web();
    FILE = null; META = null; DS = null;
    syncParts();
    if (!(await relistLanded(op)) || AVAIL !== true) return;
    if (!RUN_TABBED) { TAB = L.firstTab(); RUN_TABBED = true; syncParts(); }
    await pickFile(path, keep);
  }

  /**
   * Scopes the H5 listing to an artifact workdir and re-lists if already revealed.
   * @param {string|null} name Artifact name or root directory, or null for all roots.
   * @returns {Promise<void>}
   */
  function setRoot(name) {
    const next = name ? String(name) : null;
    if (next === ROOT) return Promise.resolve();
    ROOT = next;
    syncParts();
    return LISTED ? relist(true) : Promise.resolve();
  }
  // "Latest" is only true of the listing it was read from: a new run re-lists quietly when on screen and marks the
  // listing stale otherwise.
  let STALE = false;
  async function refreshList() {
    if (AVAIL !== true || !LISTED) return;
    const scope = ROOT, ls = LISTS.begin();
    const p = await api("h5_list", listBody(), ls.signal);
    if (scope !== ROOT || !ls.live() || p.ok !== true) return;
    setFiles(p);
    syncParts();
    L.renderFiles();
    L.renderCard();
    loadState();
  }
  function setFiles(p) {
    STALE = false;
    SCOPED_LISTING = !!(ROOT);
    FILES = (Array.isArray(p.entries) ? p.entries : [])
      .slice().sort((a, b) => (+b.mtime || 0) - (+a.mtime || 0));
    TRUNC = !!p.truncated;
  }
  // A repaint in place keeps the reader's place: each scroller's offsets and the focused control.
  const PLACES = ["#h5Pane", "#h5Body", "#h5Files", "#h5View", "#h5View .h5-scroll"];
  function keepPlace(paint) {
    const at = PLACES.map(q => [...document.querySelectorAll(q)].map(e => [e.scrollTop, e.scrollLeft]));
    const ae = document.activeElement;
    const focus = ae && ae.id && $("h5Pane").contains(ae) ? ae.id : null;
    // text typed and not yet committed stays typed in the rebuilt boxes: the focused box, and the shape pair, which
    // commits only on its grid button. The focused box goes back last. The Diff tab's boxes are drawn from the
    // tolerance the diff uses (renderDiff), so a box never shows a number the diff is not using.
    const typed = [...new Set([$("h5ShR"), $("h5ShC"), focus ? ae : null])]
      .filter(i => i && i.tagName === "INPUT" && i.value !== i.defaultValue)
      .map(i => [i.id, i.value]).sort((a, b) => (a[0] === focus) - (b[0] === focus));
    if (typed.some(t => t[0] === focus)) ae.value = ae.defaultValue;   // so that removing it commits nothing
    const DRAWN_FROM_STATE = ["h5Atol", "h5Rtol", "h5WorstK"];
    for (let i = typed.length - 1; i >= 0; i--) if (DRAWN_FROM_STATE.includes(typed[i][0])) typed.splice(i, 1);
    paint();
    PLACES.forEach((q, i) => document.querySelectorAll(q).forEach((e, j) => {
      const s = at[i][j];
      if (s) { e.scrollTop = s[0]; e.scrollLeft = s[1]; }
    }));
    const now = focus && $(focus);
    if (now && document.activeElement !== now) now.focus({ preventScroll: true });
    typed.forEach(([id, v]) => {
      const n = $(id);
      if (!n) return;
      // the shape pair commits only on its grid button or Enter, so its text goes back as typed
      if (id === "h5ShR" || id === "h5ShC") { n.value = v; return; }
      // the focused box's text goes back as the reader's own edit, so Enter or leaving it commits it as before
      if (n !== document.activeElement) return;
      n.select();
      if (!document.execCommand("insertText", false, v)) n.value = v;
    });
    if (typed.some(([id]) => id === "h5ShR" || id === "h5ShC")) D.markShapeNow();
  }
  const sameShape = (a, b) => !!a && !!b && String(a.shape) === String(b.shape) && a.dtype === b.dtype;
  // Where the slice of ds opens in a new file whose meta describes it as nd: a list stays a list, at its offset
  // while that is inside the data, and a grid keeps its shape and window while the dataset keeps its shape.
  function carrySlice(ds, nd, meta) {
    const total = (nd.shape || []).reduce((a, b) => a * (+b || 1), 1);
    if (!GRID.shape) return { shape: null, offset: SL.offset < total ? SL.offset : 0 };
    if (sameShape(dsOf(ds), nd)) return { shape: GRID.shape, offset: SL.offset };
    return { shape: D.seedShape(nd, meta.attrs || {}), offset: 0 };
  }
  // Reads what the view shows of ds in the run file at path (described by meta) and answers its paint, null when
  // the view cannot be kept as it is (the open view then repaints the usual way), or false when H5Web's new frame
  // never drew (the old view stays). H5Web draws the new file under the frame on screen and swaps it in before this
  // answers. live() says the reader has not moved meanwhile.
  async function prepareView(path, meta, ds, live) {
    const el = $("h5View"), nd = (meta.datasets || []).find(d => d.key === ds);
    if (!el || !nd || ds !== DS) return null;
    const has = (k) => (meta.datasets || []).some(d => d.key === k);
    if (TAB === "slice") {
      if (GRID.seeded !== FILE + "\u0000" + DS) return null;
      const p = await api("h5_slice", D.sliceAsk(path, ds, carrySlice(ds, nd, meta)));
      if (!p.ok) return null;
      return () => D.paintSlice(el, p);
    }
    if (TAB === "stats") {
      const p = await api("h5_stats", { path, dataset: ds, bins: 40 });
      if (!p.ok) return null;
      return () => D.paintStats(el, p, ds);
    }
    if (TAB === "diff") {
      if (!DIFF.a || !DIFF.b || !has(DIFF.a) || (!DIFF.bpath && (!has(DIFF.b) || DIFF.a === DIFF.b))) return null;
      // the new file's own tolerance for A, which the paint shows (renderDiff): nothing typed for the old file
      const [p, acc] = await Promise.all([api("h5_diff", D.diffAsk(path, DIFF.a, DIFF.b, false, D.diffTol(path, meta))),
        window.AccView ? api("h5_accuracy", D.diffAsk(path, DIFF.a, DIFF.b, true)) : null]);
      if (!p.ok) return null;
      return () => D.renderDiff(el, { p, acc });
    }
    if (TAB !== "h5web" || !W.H5W.frame || !W.H5W.frame.isConnected) return null;
    let libs;
    try { libs = await W.h5webLibs(); } catch (e) { return null; }
    W.H5W.buf = W.H5W.bufFor = null;   // the shown frame holds its own copy; a remount reads the file again
    const d = await D.fetchRaw(path);
    if (!d.ok || !live()) return null;
    const pick = (sel) => {
      const k = String(sel || "").replace(/^\//, "");
      return "/" + (k && has(k) ? k : ds);
    };
    if (!(await W.swapH5Web(libs, d.buf, base(path), path + ":" + ds, pick, live))) return false;
    return () => { W.H5W.buf = d.buf; W.H5W.bufFor = path; };
  }
  // A run of the kernel on screen opens its .h5 where the reader was: the same buffer, tab, window, selection and
  // scroll, wherever the new file has them. The file and what the view shows of it are read first and painted in one
  // step, so new values replace the old ones in place and the pane never blanks between them. A state's run (forState,
  // from followState) opens only while that state is still the one on screen.
  async function followRun(path, forState) {
    // a listing on its way (a refresh) opens the run once it lands
    if (AVAIL !== true) { if (AVAIL === undefined) FOLLOW = { path, fn: FUNC, st: forState }; return; }
    const op = OPENS.begin(), ls = LISTS.begin(), scope = ROOT, fn = FUNC, was = { file: FILE, ds: DS, tab: TAB };
    // the dataset is where it was, or where the reader moved it inside H5Web, which the new frame follows
    const sameDs = () => DS === was.ds || (TAB === "h5web" && DS === L.getH5wMoved());
    const live = () => op.live() && scope === ROOT && FUNC === fn && FILE === was.file &&
      (!forState || L.stateNow() === forState);
    W.dropNextH5Web();             // an earlier run's frame still drawing never lands after this one starts
    // which runs measured the state on screen is read with the file, so the card never says "other build" between
    const st = ROOT ? L.stateNow() : null;
    const [meta, list, state] = await Promise.all([api("h5_meta", { path }, op.signal),
                                                   api("h5_list", listBody(), ls.signal),
                                                   st ? readState(st, ROOT, fn) : null]);
    if (!live()) return;
    const listed = ls.live() && list.ok === true;
    // a new file that cannot be read or drawn leaves the open one in place, and its card says a newer run exists
    const stay = () => { if (listed) { setFiles(list); syncParts(); L.renderFiles(); L.renderCard(); loadState(); } };
    if (meta.ok === false || !(meta.datasets || []).length) return stay();
    const ds = firstDs(meta, DS), view = VIEWS.now();
    const paint = META && META.ok !== false && DS === ds && TAB === was.tab
      ? await prepareView(path, meta, ds, live) : null;
    if (!live()) return;
    // a frame that never drew keeps the old file, unless the reader moved meanwhile: the new view reads the new one
    if (paint === false && view.live() && sameDs() && TAB === was.tab) return stay();
    keepPlace(() => {
      // the slice opens where it was (carrySlice), read against the old file's description of the dataset
      const nd = meta.datasets.find(d => d.key === was.ds);
      const at = nd && GRID.seeded === was.file + "\u0000" + was.ds ? carrySlice(was.ds, nd, meta) : null;
      fileStartedAt = performance.now();
      FILE = path; META = meta;
      if (listed) setFiles(list);
      if (state && st === L.stateNow()) { STATES.cancel(); STATE_INFO = state.info; STATE_FOR = state.info ? st : null; }
      syncParts();                 // h5webKey below reads the list part's META, which must be the new file's
      // a reader's move meanwhile (another window, tolerance, dataset or tab) repaints from the new file instead
      // an H5Web frame that swapped in already shows the new file, whatever tabs the reader visited meanwhile
      const kept = !!paint && sameDs() && TAB === was.tab && (view.live() || TAB === "h5web");
      VIEWS.cancel();              // views of the old file still in flight paint nothing
      // the new frame shows what the reader last picked in H5Web, or the old dataset when the new file lacks it
      const shown = kept && TAB === "h5web" ? L.h5webKey(W.H5W.sel) : null;
      if (shown && shown !== DS) DS = shown;
      if (!kept && DS !== ds && !meta.datasets.some(d => d.key === DS)) { DS = ds; SL.offset = 0; }
      if (at && DS === was.ds) { GRID.shape = at.shape; SL.offset = at.offset; GRID.seeded = path + "\u0000" + DS; }
      if (DIFF.a && !meta.datasets.some(d => d.key === DIFF.a)) DIFF.a = DIFF.b = null;
      if (!DIFF.bpath && DIFF.b && !meta.datasets.some(d => d.key === DIFF.b)) DIFF.b = null;
      syncParts();
      L.renderFiles(); L.renderCard(); L.renderDatasets(); L.renderTabs();
      if (kept) paint(); else renderView();
    });
    if (!state) loadState();
  }
  // A working-state move to a state that has its own run file (an Undo, a rebuild of an earlier source) opens the
  // newest of them where the reader is, as a new run does (followRun), so the values on screen are this state's. It
  // waits for this state's runs (loadState); an open by the reader meanwhile owns the pane. A run file of this state,
  // or a file the reader opened for itself, stays. Answers whether the shown pane is following (it paints the card).
  function followState(st) {
    const run = FILE ? L.runOfCur() : null;
    if (!run || !follows() || L.atState({ run })) return false;
    const lat = L.latestRun(FUNC), path = lat ? absOf(lat) : null;
    if (!path || L.isCur(path)) return false;
    if (!paneShown()) { FOLLOW = { path, fn: FUNC, st }; return false; }
    followRun(path, st);
    return true;
  }
  // A held run (FOLLOW) opens for the kernel it landed for, and a state's only while that state is on screen.
  function followable(f) { return f.fn === FUNC && (!f.st || f.st === L.stateNow()) && follows(); }
  // A new run follows the reader from an empty pane or a run of this kernel. A file opened for itself (a plain file,
  // another kernel's run, a saved copy) stays, and its card says a newer run exists.
  function follows() {
    if (!FILE) return true;
    const run = L.runOfCur(), e = L.curEntry();
    return !!run && !(e && e.saved) && (!FUNC || String(run.function || "") === FUNC) &&
      (!run.artifact || String(run.artifact) === ROOT);
  }
  document.addEventListener("kscope:status", L.gpuMoved);
  // A new run of the kernel on screen opens its file in the shown pane (followRun). A run that lands while the pane
  // is hidden opens on the pane's next reveal (FOLLOW).
  document.addEventListener("kscope:run-h5", (e) => {
    const d = (e && e.detail) || {};
    if (!LISTED || !d.name || String(d.name) !== ROOT) return;
    const fresh = d.h5_path && (!FUNC || !d.function || String(d.function) === FUNC) ? String(d.h5_path) : null;
    if (paneShown()) { if (fresh && follows()) followRun(fresh); else refreshList(); }
    else { STALE = true; if (fresh) FOLLOW = { path: fresh, fn: FUNC }; }
  });
  let WAS_SHOWN = false;
  document.addEventListener("kscope:panes-applied", () => {
    const shown = paneShown();
    if (shown && !WAS_SHOWN) {
      const f = FOLLOW;
      FOLLOW = null;
      if (f && followable(f)) followRun(f.path, f.st);
      else if (STALE || f) refreshList();
    }
    WAS_SHOWN = shown;
    // the reader restored or re-made the maximise themselves: Back leaves it to them
    const lay = Panes.layout ? Panes.layout() : null;
    if (!(lay && lay.focused === "h5")) MAXED_BY_EXPAND = false;
  });
  document.addEventListener("kscope:subject", (e) => {
    const d = e && e.detail ? e.detail : {};
    if (d.phase === "prepare") return;
    SUBJ = { project: d.project || null, target: d.target || null };
    const fn = d.func ? String(d.func) : null;
    const look = d.look || null;
    const moved = fn !== FUNC || look !== LOOK || (d.file || null) !== SUBJFILE;
    if (fn !== FUNC) FOLLOW = null;
    FUNC = fn;
    LOOK = look;
    SUBJFILE = d.file || null;
    const f = d.file || null;
    const next = f ? String(f).replace(/\.json$/, "") : null;
    if (next !== ROOT) {
      STATE_INFO = null; STATE_FOR = null; SHOW_ALL = false; FOLLOW = null; MOVED_TO = null;
      syncParts();
      setRoot(next);
    } else if (moved && AVAIL === true) {
      syncParts();
      L.renderFiles(); L.renderCard(); if (LISTED) loadState();
    } else {
      syncParts();
    }
  });
  document.addEventListener("kscope:working", (e) => {
    const d = (e && e.detail) || {};
    const next = { file: d.file || null, state: d.state || null };
    if (next.file === WORKS.file && next.state === WORKS.state) return;
    if (next.file === WORKS.file && WORKS.state && next.state) MOVED_TO = next.state;    // a move, not a first word
    WORKS = next;
    syncParts();
    if (LISTED && AVAIL === true && !LOOK) loadState();
  });

  /**
   * Downloads the HDF5 file at `path` via `/api/h5_raw`.
   * @param {string} path Server path of the HDF5 file.
   * @returns {Promise<Object>}
   */
  async function download(path) {
    const p = await api("h5_meta", { path });
    if (p.ok === false) return p;
    const abs = p.path || path;
    const at = p.attrs || {};
    const run = at.convention === "kscope-run@2" && at.run_id ? at : null;
    // a saved copy is its run's h5_export payload (items/payload/<id>/<name>__<run>.h5)
    const name = L.downloadName(abs, run,
      /(^|\/)(h5|items\/payload\/[^/]+\.h5_export\.[0-9a-f]+)\/[^/]+__rn_[0-9a-f]{24}\.h5$/.test(abs));
    // Fetched, not linked: a refusal must read as an error, never be saved under a .h5 name.
    const d = await L.fetchDownload(abs, run, name);
    return Object.assign(d, { path: abs, partial: L.partialKeys(p) });
  }
  $("h5Pane").addEventListener("keydown", ev => {
    if (VIEW_ONLY && ev.key === "Escape") { setViewOnly(false); ev.stopPropagation(); }
  });
  window.H5View = { refresh: () => relist(true), open: openPath,
                    openRun: openRun, setRoot: setRoot, download: download,
                    refreshList: refreshList,
                    nameFor: (run) => L.downloadName("", run, false),
                    state: () => ({ state: L.stateNow(), known: !!STATE_INFO, loadedFor: STATE_FOR }),
                    file: () => FILE,
                    root: () => ROOT,
                    viewOf };   // observation seams for the UI tests
})();
