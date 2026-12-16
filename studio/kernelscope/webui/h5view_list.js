"use strict";
// The H5 explorer's left column and file card: listing, grouping, state labels, card, downloads, and buffer/dataset rows.
(function () {
  let FILES, TRUNC, ROOT, FUNC, SUBJ, SCOPED_LISTING, FILE, META, DS, WANT, TAB, VIEW_ONLY,
      LOOK, SUBJFILE, WORKS, STATE_INFO, STATE_FOR, RAN, SHOW_ALL, CARD_OPEN, fileStartedAt,
      SL, DIFF, body, esc, base, absOf, dsOf, dtypeOf, shownChip, shapeStr,
      pickFile, followRun, renderView, onShowAll, onCardOpen, onPickDs, onWant, onTabPick, onViewOnly;

  /**
   * Binds shared H5View state and callbacks into the listing/card part.
   * @param {Object} h Shared state snapshot and orchestrator callbacks.
   * @returns {void}
   */
  function bind(h) {
    ({ FILES, TRUNC, ROOT, FUNC, SUBJ, SCOPED_LISTING, FILE, META, DS, WANT, TAB, VIEW_ONLY,
        LOOK, SUBJFILE, WORKS, STATE_INFO, STATE_FOR, RAN, SHOW_ALL, CARD_OPEN, fileStartedAt,
        SL, DIFF, body, esc, base, absOf, dsOf, dtypeOf, shownChip, shapeStr,
        pickFile, followRun, renderView, onShowAll, onCardOpen, onPickDs, onWant, onTabPick, onViewOnly } = h);
  }

  const $ = (id) => document.getElementById(id);

  // The current kernel's runs newest first (LATEST_N open), then saved copies and other kernels' runs, each folded.
  const LATEST_N = 5;
  function isRun(f) { return !!(f && f.run && f.run.run_id); }
  function fnLabel(fn) {
    const F = typeof window !== "undefined" && window.FnNames;
    return (F && fn) ? F.label(String(fn)) : String(fn || "");
  }
  let NOW = () => Date.now();
  function ago(mtime) {
    const t = +mtime;
    if (!(t > 0)) return "";
    const s = Math.max(0, Math.round(NOW() / 1000 - t));
    if (s < 60) return "just now";
    if (s < 3600) return Math.round(s / 60) + " min ago";
    if (s < 86400) return Math.round(s / 3600) + " h ago";
    if (s < 30 * 86400) return Math.round(s / 86400) + " d ago";
    return new Date(t * 1000).toISOString().slice(0, 10);
  }
  function stamp(mtime) {
    return (+mtime > 0)
      ? new Date(+mtime * 1000).toISOString().slice(0, 16).replace("T", " ") + " UTC" : "";
  }
  function shortRun(rid) { return String(rid || "").slice(0, 9); }
  function vshort(v) {
    return v ? (typeof KVName !== "undefined" ? KVName.short(v) : String(v).slice(0, 10)) : "";
  }
  // The run's own written time, never the file's mtime: opening a run rewrites the file, which made an older run "the latest".
  function whenOf(f) {
    const w = f && f.run ? +f.run.written : NaN;
    return w > 0 ? w : null;
  }
  function byRunTime(a, b) {
    const wa = whenOf(a), wb = whenOf(b);
    if (wa !== wb) {
      if (wa == null) return 1;
      if (wb == null) return -1;
      return wb - wa;
    }
    const ra = String((a.run || {}).run_id || ""), rb = String((b.run || {}).run_id || "");
    return ra < rb ? 1 : ra > rb ? -1 : 0;
  }
  function shownWhen(f) { return whenOf(f) || f.mtime; }

  /**
   * Groups H5 listing entries into the current kernel's runs, saved copies, other kernels, and plain files.
   * @param {Array<Object>} files Raw listing entries.
   * @param {string|null} fn Active kernel function name.
   * @param {boolean} scoped Whether the listing is scoped to a single artifact root.
   * @returns {{mine: Array<Object>, saved: Array<Object>, kernels: Array<{fn: string, rows: Array<Object>}>, other: Array<Object>}}
   */
  function groupFiles(files, fn, scoped) {
    const out = { mine: [], saved: [], kernels: [], other: [] };
    const byFn = new Map();
    (files || []).forEach(f => {
      if (scoped && f.saved && isRun(f)) { out.saved.push(f); return; }
      if (!scoped || !isRun(f)) { out.other.push(f); return; }
      const k = String(f.run.function || "");
      if (!fn || k === fn) { out.mine.push(f); return; }
      if (!byFn.has(k)) byFn.set(k, []);
      byFn.get(k).push(f);
    });
    out.mine.sort(byRunTime);
    out.saved.sort(byRunTime);
    out.kernels = [...byFn].map(([k, rows]) => ({ fn: k, rows: rows.sort(byRunTime) }))
      .sort((a, b) => byRunTime(a.rows[0], b.rows[0]));
    return out;
  }
  function dirGroups(files) {
    const g = new Map();
    (files || []).forEach(f => {
      const parts = String(f.path || "").split("/");
      const k = String(f.root || "").split("/").pop() + "/" +
        (parts.length > 1 ? parts[0] + "/" : "");
      if (!g.has(k)) g.set(k, []);
      g.get(k).push(f);
    });
    return [...g].map(([dir, rows]) => ({ dir, rows }));
  }

  /**
   * Finds the newest non-saved run entry matching the active state for a function.
   * @param {string|null} fn Function name.
   * @returns {Object|null}
   */
  function latestRun(fn) {
    // A saved state's measure-only run belongs to that state, never this kernel's latest.
    return FILES.filter(f => isRun(f) && !f.saved && String(f.run.function || "") === fn &&
                        (STATE_INFO ? atState(f) : f.run.measured_from !== "look"))
      .sort(byRunTime)[0] || null;
  }
  function stateNow() {
    if (LOOK) return LOOK;
    if (WORKS.file && WORKS.file === SUBJFILE) return WORKS.state;
    const O = typeof window !== "undefined" ? window.OutputPane : null;
    return (O && O.workingState && O.workingState()) || null;
  }
  function stateOf(f) {
    const rid = f && f.run && f.run.run_id;
    if (!STATE_INFO || !rid) return null;
    return STATE_INFO[rid] || { match: null, vid: null };
  }
  function atState(f) { const st = stateOf(f); return !STATE_INFO || !!(st && st.match); }
  function stateLabel(f) {
    const st = stateOf(f);
    if (!st) return "";
    if (st.match) return "this state";
    return "other build" + (st.vid ? " " + vshort(st.vid) : "");
  }
  function isCur(abs) { return !!abs && (abs === FILE || !!(META && META.path === abs)); }
  function runRowHtml(f, latest) {
    const r = f.run, abs = absOf(f);
    const bits = [(ResultGpu.name(r.gpu_type, r.device_name)), r.mode === "compare" ? "compare" : "",
                  r.patch_id ? "p" + r.patch_id : "", r.input_set || "",
                  r.measured_from === "look" ? "from look · " + vshort(r.measured_version_id || "") : ""]
      .filter(Boolean);
    const t = [abs, fnLabel(r.function), r.input_set ? "data from " + r.input_set : "", (ResultGpu.name(r.gpu_type, r.device_name)), stamp(shownWhen(f)),
               typeof f.bytes === "number" ? fmtBytes(f.bytes) : ""].filter(Boolean).join(" · ");
    return `<button type="button" class="h5-file h5-run${isCur(abs) ? " h5-sel" : ""}" ` +
      `data-ks-key="f:${esc(abs)}" data-ks-act="pick-file" data-path="${esc(abs)}" title="${esc(t)}">` +
      `<span class="h5-when">${esc(ago(shownWhen(f)))}</span>` +
      `<span class="h5-rid">${esc(shortRun(r.run_id))}</span>` +
      (FUNC && String(r.function || "") === FUNC ? ""
        : `<span class="h5-rk" title="${esc(r.function || "")}">${esc(fnLabel(r.function) || "?")}</span>`) +
      (stateLabel(f) ? `<span class="h5-rstate h5-st-${atState(f) ? "here" : "other"}">${esc(stateLabel(f))}</span>` : "") +
      (typeof f.bytes === "number" ? `<span class="h5-bytes">${esc(fmtBytes(f.bytes))}</span>` : "") +
      (f.saved ? `<span class="h5-rmeta">saved copy</span>` : "") +
      (bits.length ? `<span class="h5-rmeta">${esc(bits.join(" · "))}</span>` : "") +
      (latest ? `<span class="h5-latest">latest</span>` : "") +
      `</button>`;
  }
  function fileRowHtml(f) {
    const abs = absOf(f);
    const t = abs + (typeof f.bytes === "number" ? " · " + fmtBytes(f.bytes) : "") +
      (f.mtime ? " · " + stamp(f.mtime) : "");
    return `<button type="button" class="h5-file${isCur(abs) ? " h5-sel" : ""}" ` +
      `data-ks-key="f:${esc(abs)}" data-ks-act="pick-file" data-path="${esc(abs)}" title="${esc(t)}">${esc(f.path)}` +
      (typeof f.bytes === "number"
        ? ` <span class="h5-bytes">${esc(fmtBytes(f.bytes))}</span>` : "") +
      `</button>`;
  }
  // A fold the reader opened stays open when the list is rebuilt (the first status answer or a new run repaints it),
  // as SHOW_ALL keeps show all; only a click on its summary changes it.
  const OPEN_FOLDS = new Set();
  function fold(summary, inner, open, key) {
    return `<details class="h5-fold" data-ks-key="fold:${esc(key)}" data-fold="${esc(key)}"${open || OPEN_FOLDS.has(key) ? " open" : ""}>` +
      `<summary>${summary}</summary>${inner}</details>`;
  }
  function rowsOf(rows) { return rows.map(f => isRun(f) ? runRowHtml(f, false) : fileRowHtml(f)).join(""); }
  function holdsCur(rows) { return rows.some(f => isCur(absOf(f))); }

  // The first status read fires no kscope:status, so a list painted before it answers asks once and repaints.
  let STATUS_ASKED = false, NO_GPU = false;
  function noGpu() {
    const st = Panes.statusSync ? Panes.statusSync() : null;
    if (!st && !STATUS_ASKED && Panes.probeStatus) {
      STATUS_ASKED = true;
      Panes.probeStatus().then(gpuMoved, () => {});
    }
    return (NO_GPU = !!st && !Panes.execAvailable(st));
  }
  // A GPU that comes or goes rewords the list's next step. Only then a repaint, so the status re-reads of a
  // checking capability never rebuild the list (and close folds) for nothing.
  function gpuMoved() { const was = NO_GPU; if (noGpu() !== was) renderFiles(); }

  /**
   * Renders the H5 runs and files column inside #h5Files.
   * @returns {void}
   */
  function renderFiles() {
    function emptyHtml(others) {
      const who = FUNC ? `<code>${esc(fnLabel(FUNC))}</code>` : "this kernel";
      if (!ROOT)
        return `<div class="h5-empty h5-first"><b>No .h5 or .pt files on this server yet.</b> ` +
          `Every run writes one: its inputs, outputs, references and diffs, ` +
          `to browse, plot and diff here.</div>`;
      // "No .h5", not "no runs": a recorded run (a tutorial's) may have stored no .h5, and the Overview shows it.
      const mine = RAN && RAN.key === ROOT + "\u0000" + (FUNC || "");
      const ran = mine ? RAN.n : 0, more = mine && RAN.more ? "+" : "";
      return `<div class="h5-empty h5-first"><b>No .h5 of ${who} yet.</b> ` +
        (ran ? `Its ${ran}${more} recorded run${ran === 1 && !more ? "" : "s"} stored none. `
          : `A run saves its inputs, outputs, references and differences here. `) +
        // run is grey with no GPU: name what is missing instead (null status: not probed yet, so the usual step)
        (noGpu() ? `A run makes one once a GPU is connected (see Overview)`
          : `Press <b>run</b> in the Execution pane to make one`) +
        (others ? "; files of other kernels are under show all below." : ".") + `</div>`;
    }
    const el = $("h5Files");
    if (!el) return;
    // The server stopped early: never show a short list as complete.
    const note = TRUNC
      ? `<div class="h5-empty h5-trunc" title="The server's file walk stopped at its cap">listing ` +
        `truncated: some .h5/.pt files are missing. Pick a narrower root.` +
        `</div>`
      : "";
    if (!FILES.length) {
      el.innerHTML = note + emptyHtml();
      return;
    }
    let html = note;
    // A fold opens for the open file, and for the row that has the focus: a repaint that moves that row into a closed
    // fold (the run's state answering puts a run of no known state under show all) dropped the focus onto another
    // control, which took the reader's Enter.
    const ae = typeof document !== "undefined" ? document.activeElement : null;
    const focused = ae && el.contains(ae) && ae.matches(".h5-file") ? ae.dataset.path : null;
    const holds = (rows) => holdsCur(rows) || (!!focused && rows.some(f => absOf(f) === focused));
    const g = groupFiles(FILES, FUNC, SCOPED_LISTING);
    const allFold = (n, what, inner) => {
      if (!n) return "";
      const open = SHOW_ALL || holds(inner.rows);
      return `<details class="h5-all"${open ? " open" : ""}><summary class="h5-showall">` +
        `show all <span class="h5-dsmeta">${esc(what)}</span></summary>${inner.html}</details>`;
    };
    const count = (n, one, many) => n ? n + " " + (n === 1 ? one : many) : "";
    if (SCOPED_LISTING) {
      const here = g.mine.filter(atState), away = g.mine.filter(f => !atState(f));
      const mineSaved = (f) => !FUNC || String(f.run.function || "") === FUNC;
      const savedHere = g.saved.filter(f => mineSaved(f) && atState(f));
      const savedAway = g.saved.filter(f => !(mineSaved(f) && atState(f)));
      const st = STATE_FOR;
      html += `<div class="h5-root" title="${esc(FUNC || "")}">${FUNC ? "runs of " + esc(fnLabel(FUNC)) : "runs"}` +
        (STATE_INFO && st ? ` <span class="h5-state" data-vid="${esc(st)}" title="${esc(st)}">at ${st === LOOK ? "looked" : "working"} ${esc(vshort(st))}</span>` : "") +
        `</div>`;
      if (!here.length)
        html += `<div class="h5-empty">none yet` + (STATE_INFO ? " at this state" : "") +
          (noGpu() ? "" : ` — press <b>run</b>`) + (away.length || g.kernels.length ? "; older runs are under show all" : "") + `</div>`;
      html += here.slice(0, LATEST_N).map((f, i) => runRowHtml(f, i === 0)).join("");
      if (here.length > LATEST_N)
        html += fold(`${here.length - LATEST_N} older run${here.length - LATEST_N === 1 ? "" : "s"}`,
                     rowsOf(here.slice(LATEST_N)), holds(here.slice(LATEST_N)), "older");
      if (savedHere.length)
        html += `<div class="h5-root" title="Copies kept on the server: they survive run pruning">saved copies</div>` +
          rowsOf(savedHere.slice(0, 3)) +
          (savedHere.length > 3 ? fold(`${savedHere.length - 3} more`, rowsOf(savedHere.slice(3)), holds(savedHere.slice(3)), "saved") : "");
      const rest = away.concat(savedAway, ...g.kernels.map(k => k.rows), g.other);
      let inner = "";
      if (away.length)
        inner += `<div class="h5-root">${esc(fnLabel(FUNC) || "this kernel")}, other builds</div>` + rowsOf(away);
      if (savedAway.length)
        inner += `<div class="h5-root" title="Copies kept on the server: they survive run pruning">${savedHere.length ? "other saved copies" : "saved copies"}</div>` + rowsOf(savedAway);
      if (g.kernels.length)
        inner += `<div class="h5-root">other kernels</div>` + g.kernels.map(k =>
          fold(`<span class="h5-kfn" title="${esc(k.fn)}">${esc(fnLabel(k.fn) || "(unnamed)")}</span> ` +
               `<span class="h5-dsmeta">${k.rows.length} run${k.rows.length === 1 ? "" : "s"} · ${esc(ago(shownWhen(k.rows[0])))}</span>`,
               rowsOf(k.rows), holds(k.rows), "k:" + k.fn)).join("");
      if (g.other.length)
        inner += fold(`other files <span class="h5-dsmeta">${g.other.length}</span>`, rowsOf(g.other), holds(g.other), "other");
      // what the fold holds, each kind counted: "3 runs of other builds, 2 other files"
      const what = [count(away.length, "run of another build", "runs of other builds"),
                    count(savedAway.length, "saved copy", "saved copies"),
                    count(g.kernels.length, "other kernel", "other kernels"),
                    count(g.other.length, "other file", "other files")].filter(Boolean).join(", ");
      html += allFold(rest.length, what, { rows: rest, html: inner });
    } else {
      const inner = `<div class="h5-root">every .h5 on this server</div>` +
        dirGroups(g.other).map(d => fold(`${esc(d.dir)} <span class="h5-dsmeta">${d.rows.length}</span>`,
                                         rowsOf(d.rows), holds(d.rows), "d:" + d.dir)).join("");
      if (ROOT) html += emptyHtml(true) + allFold(g.other.length,
                                                  count(g.other.length, "file", "files") + " of other kernels on this server",
                                                  { rows: g.other, html: inner });
      else html += inner;
    }
    if (typeof window !== "undefined" && window.KState) {
      KState.patchHtml(el, html);
      KState.delegate(el, { "pick-file": (b) => pickFile(b.dataset.path) }, ["click"]);
    } else {
      el.innerHTML = html;
      el.querySelectorAll(".h5-file").forEach(b => {
        b.onclick = () => pickFile(b.dataset.path);
      });
    }
    el.querySelectorAll("details.h5-all").forEach(d => {
      if (d._h5Wired) return;
      d._h5Wired = true;
      d.addEventListener("toggle", () => {
        SHOW_ALL = d.open;
        if (typeof onShowAll === "function") onShowAll(d.open);
      });
    });
    // the click lands before the fold opens or closes
    el.querySelectorAll("details.h5-fold > summary").forEach(sm => {
      if (sm._h5Wired) return;
      sm._h5Wired = true;
      sm.addEventListener("click", () => {
        const d = sm.parentElement, key = d.dataset.fold;
        if (d.open) OPEN_FOLDS.delete(key); else OPEN_FOLDS.add(key);
      });
    });
  }

  function entryOf(abs) { return FILES.find(f => absOf(f) === abs) || null; }
  function curEntry() {
    if (!FILE) return null;
    return entryOf(FILE) || (META && META.path ? entryOf(META.path) : null) ||
      FILES.find(f => String(FILE).endsWith("/" + f.path) || absOf(f).endsWith("/" + FILE)) || null;
  }
  function runOfCur() {
    const e = curEntry();
    if (e && isRun(e)) return e.run;
    const at = (META && META.attrs) || {};
    return at.convention === "kscope-run@2" && at.run_id ? at : null;
  }
  function safeName(s) { return String(s || "").replace(/[^\w.\-]+/g, "_").slice(0, 80); }
  function targetOf(run) {
    const art = (run && run.artifact) || ROOT;
    return (art && art === ROOT && SUBJ.target) ? String(SUBJ.target) : String(art || "");
  }

  /**
   * Builds the download filename for an H5 file or run.
   * @param {string} abs Server path of the file.
   * @param {Object|null} run Run metadata object, if any.
   * @param {boolean} saved Whether the file is a saved copy.
   * @returns {string}
   */
  function downloadName(abs, run, saved) {
    if (run && run.run_id)
      return [targetOf(run), run.function, run.run_id].filter(Boolean).map(safeName).join("__") +
        (saved ? "__saved" : "") + ".h5";
    return safeName(base(abs)) || "file.h5";
  }

  // Which buffers hold only the glimpse: this open's report plus what earlier opens recorded (h5x full_error, full_pending).
  function partialOf(meta) {
    const m = meta || {};
    const ds = m.datasets || [];
    const failed = Object.assign({}, m.full_fetch_failed || null);
    ds.forEach(d => { if (d.full_error && !failed[d.key]) failed[d.key] = d.full_error; });
    // Past the full cap: fetched, but the run kept only a prefix, so a reopen cannot grow it.
    const capped = {};
    ds.forEach(d => {
      if (d.truncated === true)
        capped[d.key] = d.stored_elements ? d.stored_elements + " elements kept" : "a prefix kept";
    });
    const deferred = (m.full_fetch_deferred || []).concat(
      ds.filter(d => d.full_pending && !failed[d.key]).map(d => d.key)
        .filter(k => !(m.full_fetch_deferred || []).includes(k)));
    return { failed, deferred, capped };
  }
  function partialKeys(meta) {
    const p = partialOf(meta);
    return Object.keys(p.failed).concat(p.deferred);
  }
  const RAW_MAX = 256 * 1024 * 1024;       // serve /api/h5_raw's cap

  /**
   * Renders the open file's header card, download button, and details inside #h5Card.
   * @returns {void}
   */
  function renderCard() {
    const el = $("h5Card");
    if (!el) return;
    body.classList.toggle("h5-nofile", !FILE);
    if (!FILE) {
      const lat = SCOPED_LISTING ? latestRun(FUNC) : null;
      el.innerHTML = lat
        ? `<div class="h5-cardline"><span class="h5-badge h5-badge-ok">latest run</span> ` +
          `<b>${esc(shortRun(lat.run.run_id))}</b> of <code>${esc(fnLabel(FUNC))}</code> · ` +
          `${esc(ResultGpu.name(lat.run.gpu_type, lat.run.device_name) || "?")} · ${esc(ago(shownWhen(lat)))}` +
          (lat.run.input_set ? ` · data from <b>${esc(lat.run.input_set)}</b>` : "") + `</div>` +
          `<div class="h5-cardline h5-cardacts"><button type="button" class="se-btn h5-primary h5-openlatest" ` +
          `data-path="${esc(absOf(lat))}">open the latest run</button></div>`
        : !FILES.length ? ""
        : `<div class="h5-cardline h5-muted">${ROOT
            ? "No run of this kernel is open: pick one below."
            : "Pick a file below."}</div>`;
      wireCard(el);
      return;
    }
    const e = curEntry(), run = runOfCur();
    const saved = !!(e && e.saved);
    const abs = (META && META.path) || (e ? absOf(e) : FILE);
    const bytes = META && typeof META.bytes === "number" ? META.bytes
      : (e && typeof e.bytes === "number" ? e.bytes : null);
    const when = e ? shownWhen(e) : null;
    // A run that is not the one to look at says so in its badge, whose tip says why, with the button that opens the
    // right one beside it on the same line.
    let badge = "";
    const warn = (word, why, lat, label) => `<span class="h5-badge h5-badge-warn" title="${esc(why)}">${esc(word)}</span>` +
      (lat ? `<button type="button" class="se-btn h5-openlatest" data-path="${esc(absOf(lat))}">${esc(label)}</button>` : "");
    if (run && SCOPED_LISTING && FUNC) {
      const lat = latestRun(FUNC);
      if (String(run.function || "") !== FUNC) {
        badge = warn("another kernel", `This run is of ${fnLabel(run.function)}, not ${fnLabel(FUNC)} on screen.`,
                     lat, "open the latest run of " + fnLabel(FUNC));
      } else if (STATE_INFO && !atState({ run })) {
        const st = stateOf({ run });
        badge = warn("other build", `This run measured ${st && st.vid ? st.vid : "another build"}, not the state on screen.`,
                     lat, "open the latest run at this state");
      } else if (lat && lat.run.run_id !== run.run_id) {
        badge = warn("not the latest", `${shortRun(lat.run.run_id)} (${ago(shownWhen(lat))}) is newer.`,
                     lat, "open the latest");
      } else if (lat) {
        badge = `<span class="h5-badge h5-badge-ok">${saved ? "saved copy of the latest run" : "latest run"}</span>`;
      }
    }
    let head;
    if (run) {
      const bits = [(ResultGpu.name(run.gpu_type, run.device_name)) ? "GPU " + (ResultGpu.name(run.gpu_type, run.device_name)) : "", run.mode || "",
                    run.patch_id ? "patch p" + run.patch_id
                      : run.pending_apply ? "pending-apply cubin" : "original cubin"].filter(Boolean);
      head = `<div class="h5-cardline"><b>${saved ? "Saved copy of run" : "Run"} ` +
        `<span title="${esc(run.run_id)}">${esc(shortRun(run.run_id))}</span></b> of ` +
        `<code title="${esc(run.function || "")}">${esc(fnLabel(run.function) || "?")}</code>` +
        ` · target <b title="${esc(run.artifact || ROOT || "")}">${esc(targetOf(run) || "?")}</b>` +
        (SUBJ.project && SUBJ.project !== "scratch" && (run.artifact || ROOT) === ROOT
          ? ` <span class="h5-muted">in ${esc(SUBJ.project)}</span>` : "") +
        ` · ${esc(bits.join(" · "))}</div>`;
    } else {
      head = `<div class="h5-cardline"><b title="${esc(abs)}">${esc(e ? e.path : base(abs))}</b>` +
        (META && META.convention ? ` <span class="h5-dsmeta">${esc(META.convention)}</span>` : "") + `</div>`;
    }
    const meta = [when ? `written ${esc(stamp(when))} (${esc(ago(when))})` : "",
                  bytes != null ? esc(fmtBytes(bytes)) : "",
                  `<span class="h5-path" title="${esc(abs)}">${esc(abs)}</span>`].filter(Boolean).join(" · ");
    const ready = !!(META && META.ok !== false && !suiteCases());
    const big = bytes != null && bytes > RAW_MAX;
    const part = ready ? partialOf(META) : { failed: {}, deferred: [], capped: {} };
    const short = Object.keys(part.failed).concat(part.deferred);
    const dname = downloadName(abs, run, saved);
    const off = !ready || big;
    const HS = typeof H5Store !== "undefined" ? H5Store : null;
    const dtip = big ? `${fmtBytes(bytes)}: over the server's ${fmtBytes(RAW_MAX)} download cap`
      : !ready ? "Reading it first: a run's full buffers come home before the download"
      : "Saves " + dname + " to your computer.";
    const bufs = ready && run && HS ? HS.fromMeta(META) : [];
    // the file's size from its read, in the run toolbar's words (h5store.js fileSizeText); the listing's size until
    // then, so the button beside it does not move when the read lands
    const kib = ready && HS && typeof META.bytes === "number" ? HS.fileSizeText(META, bufs)
      : HS && bytes != null ? HS.fmtKiB(bytes) : "";
    const dl = (kib ? `<span class="se-note h5-size">${esc(kib)}</span>` : "") +
      `<button type="button" class="se-btn h5-primary h5-dl" id="h5Download"${off ? " disabled" : ""}` +
      ` title="${esc(dtip)}" data-tip="help">&#8681; Download .h5</button>` +
      `<span class="h5-dlmsg" id="h5DlMsg" role="status"></span>`;
    // the line names what is open: a run by its short id, because the runs list scrolls its selected row away
    // (its GPU and age stay on that row and in File details), and a file that is not a run by its path
    const title = run ? `<b class="h5-runname" title="${esc(run.run_id)}">${esc(shortRun(run.run_id))}</b>`
      : `<b title="${esc(abs)}">${esc(e ? e.path : base(abs))}</b>`;
    // Buffers whose full copy did not come home say so in a chip on the run line, by the names their rows use, its tip
    // saying why, with the button that reads the file again in place, which fetches the rest. A buffer cut at the
    // server's size cap has nothing to fetch, so its row's "first N of M" and its tip say it alone.
    const shortNames = short.map(bufName);
    const names = (ks) => ks.slice(0, 2).join(", ") + (ks.length > 2 ? " +" + (ks.length - 2) : "");
    // only a buffer the GPU server still holds (full_pending: its fetch reference lives) can still come home; one
    // whose fetch failed for good (full_error, the reference gone) cannot, and a read again would change nothing
    const canFetch = short.filter(k => (dsOf(k) || {}).full_pending || part.deferred.includes(k));
    const why = (k, i) => shortNames[i] + ": " + (canFetch.includes(k)
      ? (part.failed[k] ? part.failed[k] + "; fetch the rest to try again" : "not fetched yet")
      : "the rest is gone from the GPU server" + (part.failed[k] ? " (" + part.failed[k] + ")" : ""));
    const glimpse = short.length
      ? `<span class="h5-badge h5-badge-warn h5-glimpse" title="${esc("Only the first part of " +
          shortNames.join(", ") + " came home from the GPU server, so viewing and downloading show that part. " +
          short.map(why).join("; ") + ".")}">first part only: ${esc(names(shortNames))}</span>` +
        (canFetch.length ? `<button type="button" class="se-btn h5-refetch" id="h5Refetch">fetch the rest</button>` : "")
      : "";
    const attrsHtml = META ? Object.entries(META.attrs || {}).map(([k,v]) =>
      `<div class="h5-attr"><b>${esc(k)}</b> ${esc(String(v))}</div>`).join("") : "";
    // the chips come after Download, so a read that lands with them never moves the button
    // Which input set this file holds: a compare may run several and keeps one (docs/INPUT_CHECKS.md).
    const others = run && run.input_sets_other ? String(run.input_sets_other) : "";
    const setChip = run && run.input_set
      ? `<span class="se-note h5-inputset"${others ? ` title="${esc(others + ": judged on the GPU server, not saved")}" data-tip="info"` : ""}>` +
        `data from <b>${esc(run.input_set)}</b>${others ? ", the other input sets not saved" : ""}</span>` : "";
    el.innerHTML = `<div class="h5-cardline h5-cardacts">${title}${badge}${dl}${glimpse}${setChip}` +
      `<details class="h5-file-details"${CARD_OPEN ? " open" : ""}><summary>File details</summary>` +
      head + `<div class="h5-cardline h5-muted">${meta}</div>` +
      `<div class="h5-cardline h5-muted">downloads as <code>${esc(dname)}</code></div>` +
      `<div class="h5-attrs">${attrsHtml}</div></details></div>`;
    wireCard(el);
    el.querySelector(".h5-file-details").addEventListener("toggle", (e) => {
      CARD_OPEN = e.target.open;
      if (typeof onCardOpen === "function") onCardOpen(e.target.open);
    });
    const rf = el.querySelector(".h5-refetch");
    // as a re-run's file is read (followRun): the view stays on screen until the new read replaces it
    if (rf) rf.onclick = () => followRun(FILE);
    const b = $("h5Download");
    if (b) b.onclick = async () => {
      const msg = $("h5DlMsg");
      if (msg) msg.innerHTML = KElapsed.wait("downloading…");
      const d = await fetchDownload(abs, run, dname);
      const m2 = $("h5DlMsg");
      if (!m2) return;
      m2.className = "h5-dlmsg" + (d.ok ? "" : " h5-warn");
      m2.textContent = d.ok ? "saved" + (short.length ? " (glimpse only for " + short.join(", ") + ")" : "")
        : "download failed: " + d.error;
    };
  }
  function wireCard(el) {
    el.querySelectorAll(".h5-openlatest").forEach(b => {
      b.onclick = () => pickFile(b.dataset.path);
    });
  }
  // run binds the bytes to the run the page names: the serve refuses (409) a file that now holds another run.
  async function fetchDownload(abs, run, name) {
    let url = "api/h5_raw?path=" + encodeURIComponent(abs);
    if (run && run.run_id) url += "&run_id=" + encodeURIComponent(run.run_id);
    let r;
    try { r = await fetch(url, { cache: "no-store" }); }
    catch (e) { return { ok: false, error: "server unreachable" }; }
    if (!r.ok) {
      let msg = "HTTP " + r.status;
      try { msg = (await r.json()).error || msg; } catch (e) { /* not JSON */ }
      if (r.status === 404)
        msg = window.H5Store.GONE;
      return { ok: false, error: msg, status: r.status };
    }
    const url2 = URL.createObjectURL(await r.blob());
    const a = document.createElement("a");
    a.href = url2;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url2), 60000);
    return { ok: true, name };
  }

  // kernelbox suites say expected/got; KernelScope run files (kscope-run@2) say ref/expected/out/diff_abs/diff_rel.
  function roleBadge(d) {
    // a suite's expected_<i> comes with role "ref" (h5x.py _display_role) and its expected_index: an expected, never a
    // ref. A run file's dataset says its own role (buffer_role), so a run input called expected_2 stays an input.
    const role = d.buffer_role === "expected" || (d.buffer_role == null && d.expected_index != null)
      ? "expected" : (d.role || "tensor");
    const label = role === "expected" && d.expected_index != null && d.buffer_role == null
      ? "expected#" + d.expected_index
      : role === "diff_abs" ? "diff abs" : role === "diff_rel" ? "diff rel" : role;
    return `<span class="h5-role h5-role-${esc(role)}">${esc(label)}</span>`;
  }
  const ROLE_PREFIX = { out: "out_", ref: "ref_", expected: "expected_", diff_abs: "diff_abs_", diff_rel: "diff_rel_" };
  const ROLE_ORDER = ["out", "ref", "expected", "diff_abs", "diff_rel"];
  // a run file's role attr (serve/run_h5.py, the meta's buffer_role) -> its place in an output's bundle; an input has none
  const RUN_ROLE = { output: "out", ref: "ref", expected: "expected", diff_abs: "diff_abs", diff_rel: "diff_rel" };
  // The buffer a run file's dataset of role `role` and key `key` belongs to: the key less its role's prefix, and less
  // the other name the writer gives a taken one (__p<param>, then __p<param>_2 and on) only when the name it stands for
  // is taken in the file (`keys`), so an output really called y__p1 keeps its name.
  function runBufferName(key, role, param, keys) {
    const pre = ROLE_PREFIX[role] || "", k = String(key);
    const m = k.match(new RegExp("^(.*)__p" + Number(param) + "(_\\d+)?$"));
    const whole = m && keys.has(m[1]) ? m[1] : k;
    return pre && whole.indexOf(pre) === 0 ? whole.slice(pre.length) : whole;
  }

  /**
   * Groups dataset descriptors into output role bundles, per-GPU copies, and other datasets.
   * @param {Array<Object>} ds Dataset metadata entries.
   * @returns {{outputs: Array<{name: string, roles: Array<Object>}>, gpus: Array<{name: string, copies: Array<Object>}>, rest: Array<Object>}}
   */
  function bufferGroups(ds) {
    const outs = new Map(), gpus = new Map(), rest = [];
    const bundle = (slot) => { if (!outs.has(slot)) outs.set(slot, { name: null, roles: {} }); return outs.get(slot); };
    const keys = new Set((ds || []).map(d => String(d && d.key)));
    (ds || []).forEach(d => {
      // a per-GPU copy (the plan's h5_every_gpu) groups by the buffer it names, never by its own name:
      // out_1 is GPU 1's copy of a buffer called out, not an output called 1
      if (d.gpu != null) {
        const name = String(d.buffer || d.key);
        if (!gpus.has(name)) gpus.set(name, []);
        gpus.get(name).push(d);
        return;
      }
      // a run file's dataset says its role and its buffer's param, so it groups by those, never by its name: an input
      // called out_y is no output's, and the output the writer then stored as out_y__p1 is still y's
      if (d.buffer_role != null && d.param != null) {
        const role = RUN_ROLE[d.buffer_role];
        if (!role) { rest.push(d); return; }
        const b = bundle("#" + d.param);
        b.roles[role] = d;
        if (role === "out" || b.name == null) b.name = runBufferName(d.key, role, d.param, keys);
        return;
      }
      const effRole = d.buffer_role === "expected" ? "expected" : d.role;
      const pre = (effRole === "expected" && d.expected_index != null) ? null : ROLE_PREFIX[effRole];
      if (pre && String(d.key).indexOf(pre) === 0) {
        const name = String(d.key).slice(pre.length);
        const b = bundle(name);
        b.name = name;
        b.roles[effRole] = d;
      } else rest.push(d);
    });
    return {
      outputs: [...outs.values()].map(b => ({ name: b.name, roles: ROLE_ORDER.map(r => b.roles[r]).filter(Boolean) })),
      gpus: [...gpus].map(([name, list]) => ({ name, copies: list.slice().sort((a, b) => a.gpu - b.gpu) })),
      rest,
    };
  }

  function suiteCases() {
    const s = META && META.suite;
    if (!s) return null;
    const list = Array.isArray(s) ? s : (s.cases || s.files || null);
    return Array.isArray(list) ? list : null;
  }
  function casePath(c) {
    const f = typeof c === "string" ? c
      : (c && typeof c === "object" && (c.path || c.file)) || null;
    if (!f) return null;
    return /^\//.test(f) ? f
      : String(FILE || "").replace(/\/+$/, "") + "/" + f;
  }

  /**
   * Renders the datasets/buffers column inside #h5Datasets.
   * @returns {void}
   */
  function renderDatasets() {
    const el = $("h5Datasets");
    if (!el) return;
    if (!FILE) { el.innerHTML = ""; return; }
    if (!META) {
      el.innerHTML = `<div class="h5-empty">${KElapsed.wait(`reading ${esc(base(FILE))}…`, fileStartedAt)}</div>`;
      return;
    }
    if (META.ok === false) {             // the viewer says why, in the room it has (renderView)
      el.innerHTML = "";
      return;
    }
    const cases = suiteCases();
    if (cases) {                                     // suite (directory)
      let html = `<div class="h5-root">suite · ${cases.length} case` +
        `${cases.length === 1 ? "" : "s"}` +
        (META.suite && META.suite.n_expected
          ? ` · ${esc(String(META.suite.n_expected))} expected` : "") +
        `</div>`;
      cases.forEach((c, i) => {
        const p = casePath(c);
        const name = (c && c.name) || (p ? base(p) : "case " + i);
        const extra = (c && typeof c === "object")
          ? [c.n_inputs != null ? c.n_inputs + " in" : "",
             c.n_expected != null ? c.n_expected + " exp" : ""]
            .filter(Boolean).join(" · ")
          : "";
        html += p
          ? `<button type="button" class="h5-file h5-case" ` +
            `data-path="${esc(p)}" title="${esc(p)}">${esc(name)}` +
            (c && c.error ? ` <span class="badge bad" ` +
              `title="${esc(c.error)}">broken</span>` : "") +
            (extra ? ` <span class="h5-dsmeta">${esc(extra)}</span>` : "") +
            `</button>`
          : `<div class="h5-empty" title="case entry carries no path">` +
            `${esc(String(name))}</div>`;
      });
      el.innerHTML = html;
      el.querySelectorAll(".h5-case").forEach(b => {
        b.onclick = () => pickFile(b.dataset.path);
      });
      return;
    }
    const ds = META.datasets || [];
    if (!ds.length) {
      el.innerHTML = `<div class="h5-empty">no datasets in this file</div>`;
      return;
    }
    // One row a buffer, with no role pills (four loud pills on every row were the pane's loudest thing): a click
    // shows the buffer in the viewer, in the same view (value, expected or difference) when it has it; the
    // viewer's header switches between them. A buffer the file holds only in part says how much, one whose extent the
    // file does not record says so, and one the run had but did not save (the file's buffer manifest) says that.
    const HS = typeof H5Store !== "undefined" ? H5Store : null;
    const ext = {}, held = HS ? HS.heldOf(META) : [];
    held.forEach(b => { ext[b.role + ":" + b.name] = b; });
    // only a run file says how much of each buffer it holds; any other .h5 holds its datasets whole
    const runFile = isRunFile(META);
    const partText = (b) => b.state === "unknown" ? "extent unknown" : HS.cellText(b);
    const part = (b) => b && (b.state === "summary" || b.state === "capped" || b.state === "saved" ||
                              (b.state === "unknown" && runFile))
      ? `<span class="h5-dspart" title="${esc(HS.markTitle(b))}">${esc(partText(b))}</span>` : "";
    const lost = (role) => held.filter(b => b.role === role && b.state === "none");
    const lostRow = (b) => `<div class="h5-bufrow h5-lost" title="${esc(HS.markTitle(b))}">` +
      `<span class="h5-bufname">${esc(b.name)}</span><span class="h5-dspart">not saved</span></div>`;
    const lostOut = lost("output"), lostIn = lost("input");
    const g = rowGroups(META, held);
    const cur = bufOf(DS);
    // a row opens the view the reader picked, else the buffer's own first view (viewOf). A buffer's own first view is
    // never a pick, so it does not carry, unless it is the pick carried in (the values of a buffer whose |Δ| is zero
    // everywhere, which open on their values anyway), so a pick lasts through such a buffer
    const roleOf = (d) => (d.buffer_role === "expected" ? "expected" : d.role);
    const pick = cur && cur.roles.find(d => d.key === DS);
    if (pick) {
      WANT = pick !== window.H5View.viewOf(cur) ? roleOf(pick) : roleOf(pick) === WANT ? WANT : null;
      if (typeof onWant === "function") onWant(WANT);
    }
    const want = WANT;
    // a buffer the file holds only in part shows its type and how much it holds, never the stored part's shape
    const row = (key, name, d0, extra, sel, cls, badge) =>
      `<button type="button" class="h5-ds h5-bufrow${cls ? " " + cls : ""}${sel ? " h5-sel" : ""}" data-ks-key="ds:${esc(key)}" data-ks-act="pick-ds" data-key="${esc(key)}" ` +
      `aria-pressed="${sel}" title="${esc(name)} ${esc(shapeStr(d0.shape))} ${esc(dtypeOf(d0))}` +
      `${typeof d0.nbytes === "number" ? " · " + fmtBytes(d0.nbytes) : ""}">` +
      `<span class="h5-bufname">${esc(name)}</span><span class="h5-dsmeta">${extra ? "" : esc(shapeStr(d0.shape)) + " "}${esc(dtypeOf(d0))}</span>` +
      (extra || "") + (badge || "") + `</button>`;
    let rows = "";
    // a buffer the run had but did not save takes its place among the saved ones, in the run's parameter order
    const inOrder = (items) => items.sort((a, b) => a[0] - b[0]).map(x => x[1]).join("");
    rows += inOrder(g.outputs.map(b => {
      const d = (want && b.roles.find(x => roleOf(x) === want)) || window.H5View.viewOf(b);
      return [g.pos("output:" + b.name),
              row(d.key, b.name, b.roles[0], part(ext["output:" + b.name]), b.roles.some(x => x.key === DS), "")];
    }).concat(lostOut.map(b => [g.pos("output:" + b.name), lostRow(b)])));
    const restIn = g.rest.every(d => d.role === "input"), some = g.rest.some(d => d.role === "input");
    const merge = restIn && some;
    if (g.rest.length) {
      if (g.outputs.length || lostOut.length || lostIn.length)
        rows += `<div class="h5-root">${restIn ? "inputs" : "other datasets"}</div>`;
      rows += inOrder(g.rest.map(d => [g.pos("input:" + d.key), row(d.key, d.key, d,
        d.role === "input" ? part(ext["input:" + d.key]) : "", DS === d.key, "",
        !restIn && d.role && d.role !== "tensor" && d.role !== "input" ? roleBadge(d) : "")])
        .concat(merge ? lostIn.map(b => [g.pos("input:" + b.name), lostRow(b)]) : []));
    }
    if (lostIn.length && !merge) {
      // the inputs the file does not hold, under the inputs heading: one line when it holds none of them
      rows += `<div class="h5-root">inputs</div>`;
      rows += some ? lostIn.map(lostRow).join("")
        : `<div class="h5-bufnote h5-lost" title="this file holds none of the run's inputs">` +
          `not saved: ${esc(lostIn.map(b => b.name).join(", "))}</div>`;
    }
    if (g.gpus.length)
      // every GPU's copies (the plan's h5_every_gpu) after GPU zero's own rows, under one heading
      rows += `<div class="h5-root">every GPU</div>` +
        g.gpus.map(b => {
          const d0 = b.copies[0], input = d0.role !== "out", after = d0.captured === "after_launch";
          // an input read after the launch shares its pack's slot with an output
          const what = (input ? "input" : "output") + ", read " + (after ? "after" : "before") + " the launch" +
            (input && after ? " (packed with an output)" : "");
          return `<div class="h5-buf h5-buf-gpu"><span class="h5-bufname" title="${esc(b.name)} as each GPU held it: ${esc(what)}">${esc(b.name)}</span>` +
            `<span class="h5-bufroles">${b.copies.map(d =>
              `<button type="button" class="h5-ds${DS === d.key ? " h5-sel" : ""}" data-ks-key="ds:${esc(d.key)}" data-ks-act="pick-ds" data-key="${esc(d.key)}" aria-pressed="${DS === d.key}" ` +
              `title="${esc(d.key)} ${esc(shapeStr(d.shape))}"><span class="h5-dskey">GPU ${esc(d.gpu)}</span></button>`).join("")}</span></div>`;
        }).join("");
    const html = `<div class="h5-root" data-ks-key="root">${runFile ? "buffers" : "datasets"}</div><div class="h5-bufs" data-ks-key="bufs">${rows}</div>`;
    if (typeof window !== "undefined" && window.KState) {
      KState.patchHtml(el, html);
      KState.delegate(el, { "pick-ds": (b) => pickDs(b.dataset.key) }, ["click"]);
    } else {
      el.innerHTML = html;
      el.querySelectorAll(".h5-ds").forEach(b => {
        b.onclick = () => pickDs(b.dataset.key);
      });
    }
  }
  function pickDs(key) {
    const m = focusMark();
    DS = key; SL.offset = 0; H5W_MOVED = null;
    DIFF.a = DIFF.b = null;
    if (typeof onPickDs === "function") onPickDs(key, WANT);
    renderDatasets(); renderTabs(); renderView();
    focusBack(m);
  }
  // The focused control, as a way to find it again after a repaint rebuilds it: its data-key or data-tab in the box
  // that holds it (the buffer rows, the viewer's header), or its class there. A frame that opens takes no focus from
  // it either (H5WEB_FRAME in serve/csp.py gives it back, kscope-h5web-unfocus).
  let FOCUS_AT = null, LAST_FOCUS = null;
  document.addEventListener("focusin", (e) => { if (e.target && e.target.tagName !== "IFRAME") LAST_FOCUS = e.target; });
  function focusMark() {
    const ae = document.activeElement, pane = $("h5Pane");
    const host = ae && pane && pane.contains(ae) && ae.closest("#h5Datasets, #h5Tabs");
    if (!host) return (FOCUS_AT = null);
    const attr = ae.dataset.key != null ? "key" : ae.dataset.tab != null ? "tab" : null;
    return (FOCUS_AT = { host: host.id, attr, v: attr ? ae.dataset[attr] : ae.classList[0] });
  }
  function focusBack(m) {
    const host = m && $(m.host);
    if (!host) return;
    const n = [...host.querySelectorAll("button")].find(b => m.attr ? b.dataset[m.attr] === m.v : b.classList[0] === m.v);
    if (n && document.activeElement !== n) n.focus({ preventScroll: true });
  }
  // The reader picked another dataset inside H5Web: the page's dataset follows it, so the header, the view switch
  // and the buffer rows name what the frame shows, and the frame stays as it is.
  let H5W_MOVED = null;     // the dataset H5Web last moved DS to; a pick on the page clears it
  function followH5Web(path) {
    const key = h5webKey(path);
    if (!key || key === DS) return;
    DS = H5W_MOVED = key; SL.offset = 0; DIFF.a = DIFF.b = null;
    if (typeof onPickDs === "function") onPickDs(key, WANT, true);
    renderDatasets(); renderTabs();
  }
  // The dataset key an H5Web path names in the open file, or null for a group or a path the file does not hold.
  function h5webKey(path) {
    const k = typeof path === "string" ? path.replace(/^\/+/, "") : "";
    return k && META && (META.datasets || []).some(d => d.key === k) ? k : null;
  }
  // The buffer groups in the order the buffers column lists them: the run's parameter order (the file's buffer
  // manifest, H5Store.heldOf), not the order of the file's datasets.
  function rowGroups(meta, held) {
    const g = bufferGroups((meta && meta.datasets) || []), at = {};
    (held || (typeof H5Store !== "undefined" ? H5Store.heldOf(meta) : [])).forEach((b, i) => {
      at[b.role + ":" + b.name] = i;
    });
    const by = (k) => (k in at ? at[k] : 1e9);
    g.outputs.sort((a, b) => by("output:" + a.name) - by("output:" + b.name));
    g.rest.sort((a, b) => by("input:" + a.key) - by("input:" + b.key));
    g.pos = by;
    return g;
  }
  // The name a buffers row gives a dataset: an output's without its out_ prefix (and the writer's __p suffix).
  function bufName(key) {
    const d = dsOf(key);
    const k = String(key).replace(/__p\d+$/, "");
    return d && (d.role === "out" || d.buffer_role === "output") && d.gpu == null ? k.replace(/^out_/, "") : k;
  }
  // A run's own file (serve/run_h5.py), which records its run and how much of each buffer it holds.
  function isRunFile(meta) {
    const a = (meta && meta.attrs) || {};
    return !!a.run_id || /^kscope-run@/.test(String(a.convention || (meta && meta.convention) || ""));
  }
  // The output buffer a dataset belongs to ({name, roles}), or null for an input or another dataset.
  function bufOf(key) {
    if (!key || !META) return null;
    return bufferGroups(META.datasets || []).outputs.find(b => b.roles.some(d => d.key === key)) || null;
  }
  // the switch's words: a compare run's ref is the other side's output, a plan expected is "expected"
  function roleWord(d) {
    if (d.role === "out") return "value";
    if (d.buffer_role === "expected") return "expected";
    if (d.role === "ref") return ((META && META.attrs) || {}).mode === "compare" ? "reference" : "expected";
    return d.role === "diff_abs" ? "|Δ|" : d.role === "diff_rel" ? "rel Δ" : d.role;
  }

  // H5Web first: it runs in its own frame (mountH5Web), so every page can show it.
  function firstTab() { return "h5web"; }

  /**
   * Renders the H5 viewer tab strip and role switches inside #h5Tabs.
   * @returns {void}
   */
  function renderTabs() {
    const el = $("h5Tabs");
    if (!el) return;
    if (!DS) { el.innerHTML = ""; return; }
    if (TAB === null) {
      TAB = firstTab();
      if (typeof onTabPick === "function") onTabPick(TAB);
    }
    // the buffer on screen and its views (value, expected, differences), then how to look at it
    const b = bufOf(DS), d = dsOf(DS);
    // the Diff tab compares its own A and B, so the switch between a buffer's values goes while it shows
    const views = b && b.roles.length > 1 && TAB !== "diff"
      ? `<span class="h5-views" data-ks-key="views" role="group" aria-label="which values">` + b.roles.map(x =>
          `<button type="button" class="h5-view-btn${x.key === DS ? " h5-sel" : ""}" data-ks-key="v:${esc(x.key)}" data-ks-act="pick-ds" data-key="${esc(x.key)}" ` +
          `aria-pressed="${x.key === DS}" title="${esc(x.key)}">${esc(roleWord(x))}</button>`).join("") + `</span>` : "";
    // a buffer the file holds only in part shows its whole length, as its row counts it, not the stored part's shape
    const HS = typeof H5Store !== "undefined" ? H5Store : null;
    const held = HS && d ? HS.heldOf(META).find(h => b ? h.role === "output" && h.name === b.name
      : h.role === "input" && h.name === d.key) : null;
    const whole = held && (held.state === "summary" || held.state === "capped" || held.state === "saved") &&
      held.count != null
      ? "[" + held.count.toLocaleString("en-US") + "]" : d ? shapeStr(d.shape) : "";
    const tabsHtml = `<span class="h5-cur" data-ks-key="cur" title="${esc(DS)} in ${esc(FILE || "")}"><b>${esc(b ? b.name : DS)}</b>` +
      (d ? ` <span class="h5-dsmeta">${esc(whole)} ${esc(dtypeOf(d))}</span>` + shownChip(d) : "") + `</span>` + views +
      `<span class="h5-tabset" data-ks-key="tabset" role="group" aria-label="how to look at it">` +
      [["h5web", "H5Web"], ["slice", "Slice"], ["stats", "Stats"], ["diff", "Diff"]]
        .map(([k, label]) =>
          `<button type="button" class="h5-tab${TAB === k ? " h5-sel" : ""}" data-ks-key="tab:${k}" data-ks-act="pick-tab" ` +
          `data-tab="${k}" aria-pressed="${TAB === k}">${label}</button>`)
        .join("") + `</span>` +
      `<button type="button" class="h5-expand-view" data-ks-key="expand" data-ks-act="expand-view" aria-pressed="${VIEW_ONLY}"` +
      `${VIEW_ONLY ? ` title="Back to the buffers and the runs"` : ""}>${VIEW_ONLY ? "Back" : "Expand Viewer"}</button>`;
    const pickTab = (tab) => {
      const m = focusMark();
      TAB = tab;
      if (typeof onTabPick === "function") onTabPick(TAB);
      renderTabs(); renderView(); focusBack(m);
    };
    if (typeof window !== "undefined" && window.KState) {
      KState.patchHtml(el, tabsHtml);
      KState.delegate(el, {
        "expand-view": () => onViewOnly(!VIEW_ONLY),
        "pick-ds": (x) => pickDs(x.dataset.key),
        "pick-tab": (x) => pickTab(x.dataset.tab),
      }, ["click"]);
    } else {
      el.innerHTML = tabsHtml;
      el.querySelector(".h5-expand-view").onclick = () => onViewOnly(!VIEW_ONLY);
      el.querySelectorAll(".h5-view-btn").forEach(x => { x.onclick = () => pickDs(x.dataset.key); });
      el.querySelectorAll(".h5-tab").forEach(b => { b.onclick = () => pickTab(b.dataset.tab); });
    }
  }

  window.H5ViewList = {
    bind, isRun, fnLabel, ago, stamp, shortRun, vshort, whenOf, byRunTime, shownWhen,
    groupFiles, dirGroups, latestRun, stateNow, stateOf, atState, stateLabel, isCur,
    runRowHtml, fileRowHtml, fold, rowsOf, holdsCur, noGpu, gpuMoved, renderFiles,
    entryOf, curEntry, runOfCur, safeName, targetOf, downloadName, partialOf, partialKeys,
    renderCard, wireCard, fetchDownload, roleBadge, bufferGroups, suiteCases, casePath,
    renderDatasets, pickDs, focusMark, focusBack, followH5Web, h5webKey, rowGroups,
    bufName, isRunFile, bufOf, roleWord, firstTab, renderTabs,
    getFocusAt: () => FOCUS_AT, getLastFocus: () => LAST_FOCUS,
    getH5wMoved: () => H5W_MOVED, setH5wMoved: (v) => { H5W_MOVED = v; },
  };
})();
