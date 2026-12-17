"use strict";
// The SASS trace and CUDA trace tabs, and the stored captures a first visit shows.
(function () {
  let $, beginRead, captureCurrent, captureFitsListing, chip, CUR, e2eBarHtml, esc, failWord, finishRead, fmtDurNs, fmtUs, forgetRead,
      fnShort, hasProfileFor, keepFocusIn, keptCardsHtml, ktimeRunsTicket, listFresh, lookFilter, lookShort, lookTag,
      measured, otherBuildChip, otherBuildHtml, otherBuildNote, otherVersionOf, ownerOf, pickerEntries, RUN_VERSIONS, timingOther, otherOfVid, paintKtime, paintOverview, paintProfileEmpty, paintProfileRuns, markProfileOther, paintResting, paintTabs,
      paintTiming, paintWaveVs, pickTab, post, profBody, reveal, revealResult, runPickerHtml, sassInsns, sassRowIndexOfPc,
      lightRowSource, selectedResults, selectTab, setKtimeRuns, setVerdict, staleChip, STATEV, stdoutHtml, subjKey, switchBuildHtml, verdictSlot,
      tabEl, TIMING, traceDetailsHtml, traceVerdictLine, vidsOf, VIEW, withDefaultLaunchBadge, workNow, live;
  function bind(h) {
    ({ $, beginRead, captureCurrent, captureFitsListing, chip, CUR, e2eBarHtml, esc, failWord, finishRead, fmtDurNs, fmtUs, forgetRead,
        fnShort, hasProfileFor, keepFocusIn, keptCardsHtml, ktimeRunsTicket, listFresh, lookFilter, lookShort, lookTag,
        measured, otherBuildChip, otherBuildHtml, otherBuildNote, otherVersionOf, ownerOf, pickerEntries, RUN_VERSIONS, timingOther, otherOfVid, paintKtime, paintOverview, paintProfileEmpty, paintProfileRuns, markProfileOther, paintResting, paintTabs,
        paintTiming, paintWaveVs, pickTab, post, profBody, reveal, revealResult, runPickerHtml, sassInsns, sassRowIndexOfPc,
        lightRowSource, selectedResults, selectTab, setKtimeRuns, setVerdict, staleChip, STATEV, stdoutHtml, subjKey, switchBuildHtml, verdictSlot,
        tabEl, TIMING, traceDetailsHtml, traceVerdictLine, vidsOf, VIEW, withDefaultLaunchBadge, workNow, live } = h);
  }

  // sasstrace.js (docs/SASS_TRACE.md) knows nothing of panes: `onHover`/`onPick` carry `{pc, row, seq}` and this side
  // joins the pc through the timeline's address map. A pin scrolls, a hover does not; a hovered SASS row lights its
  // records only while the capture is of the function and the bytes on screen (traceJoinsListing).
  // While a pin holds, no hover lights a mark, replaces a detail or scrolls (docs/SOURCE_IDE.md "Jump"): the SASS row
  // hover here and a trace record's hover (sasstraceLight) skip their light and still clear it. The pin itself empties
  // this hover layer when it is set or released (resetTraceHover).
  const pinHeld = () => !!(window.Panes && Panes.pinActive && Panes.pinActive());
  function resetTraceHover() {
    if (!VIEW) return;
    if (VIEW.ST && VIEW.ST.setFocusPc && VIEW.STROWLIT != null) VIEW.ST.setFocusPc(null);
    VIEW.STROWLIT = null;
    if (VIEW.STSRC != null) VIEW.STSRC = null;     // its part light is the hub's, which the pin repaints
    if (window.SassFlow && SassFlow.setKtimeFocus) SassFlow.setKtimeFocus(null, { sticky: false });
  }
  if (typeof window !== "undefined" && window.Panes && Panes.onHoverReset) Panes.onHoverReset(resetTraceHover);
  // Why the capture on screen does not describe the listing on screen, or null. A capture of another function waits for
  // its function: that listing says nothing about its bytes, and the join is off by name meanwhile.
  function sasstraceStaleWhy() {
    const s = CUR.sasstrace, c = (s && s.ctx) || {}, fnOn = $("func") ? $("func").value : null;
    // another version's capture the picker listed is only right for its own build, whatever its bytes
    const other = s && s.doc ? otherVersionOf("sasstrace", s.run_id) : null;
    if (other) return otherBuildNote(other);
    if (!s || !s.doc || !window.AppLive?.artifact?.() || !sassInsns()?.length) return null;   // no listing to judge yet
    if (c.fn && fnOn && c.fn !== fnOn) return c.stale || null;
    const fit = captureFitsListing(s.doc.sass_identity, s.cubin_sha256);
    if (fit === true) return null;
    const again = cpuNow() ? "" : " Capture SASS trace again to see this build's values.";
    return (fit === false ? "This trace measured other instructions than the listing on screen, so it lights no rows."
      : "This trace cannot be compared with the listing on screen, because one of them records no instruction bytes, so it lights no rows.") + again;
  }
  // Another version's capture says why it lights no rows in an "other build" chip on its capture line, as the Warp
  // timeline's strip does, in place of the trace's note.
  const stOtherChip = () => otherBuildChip(CUR.sasstrace && otherVersionOf("sasstrace", CUR.sasstrace.run_id)).trim();
  // A capture joins the rows only while it is of the function on screen and measured them (`ctx.stale`, read again at
  // each listing by sasstraceFollowListing).
  function traceJoinsListing() {
    const c = (CUR.sasstrace && CUR.sasstrace.ctx) || {}, fnOn = $("func") ? $("func").value : null;
    return !(c.fn && fnOn && c.fn !== fnOn) && !c.stale;
  }
  // A new listing can leave a capture on screen stale, or bring back the bytes it measured.
  function sasstraceFollowListing() {
    const s = CUR.sasstrace;
    if (!s || !s.doc) return;
    const why = sasstraceStaleWhy(), chip = stOtherChip();
    if (why === (s.ctx.stale || null) && chip === (s.ctx.chip || "")) return;
    s.ctx.stale = why; s.ctx.chip = chip;
    if (VIEW.ST && VIEW.ST.setStale) VIEW.ST.setStale(why, chip);
    resetTraceHover();
    paintTabs();
    paintOverview();
  }
  function sasstraceRowHover(i) {
    if (!VIEW.ST || !VIEW.ST.setFocusPc) return;
    const key = i == null || pinHeld() ? null : +i;   // under a pin: clear, never light
    if (key === VIEW.STROWLIT) return;
    VIEW.STROWLIT = key;
    let pc = null;
    if (key != null && CUR.sasstrace && CUR.sasstrace.doc && traceJoinsListing()) {
      const ins = sassInsns()[key];
      if (ins && ins.label == null && typeof ins.addr === "number") pc = ins.addr;
    }
    VIEW.ST.setFocusPc(pc);
  }
  function wireSassTraceRowHover() {
    if (typeof document === "undefined" || !document.addEventListener) return;
    document.addEventListener("mouseover", (e) => {
      const t = e.target;
      if (!t || !t.closest) return;
      const row = t.closest("#sass .row[data-i]");
      sasstraceRowHover(row ? +row.dataset.i : null);
    });
    const sp = $("sassPane") || $("sass");
    if (sp && sp.addEventListener) sp.addEventListener("mouseleave", () => sasstraceRowHover(null));
  }
  // A trace row's sub-expression and the SASS rows it compiled to, in listing order (span twins are one part), for
  // the function on screen: {part, text, dtype, k, n, rows: [{pc, sass}], src, i}, else null (docs/SASS_TRACE.md "Joins").
  // `i` is the row's index in the listing (`#sass .row[data-i]`).
  // `src` is the row's source line as the SASS pane names it ({where, code, key}: AppLive.rowSource), and a row with
  // lineinfo but no sub-expression of its own answers {part: null, src}. `sass` is the trace's own text of the row: a
  // listing whose row at that pc reads otherwise (another build, a patch) joins nothing. One row list per part,
  // shared by its rows.
  const ST_GROUPS = new WeakMap();
  const sameText = (a, b) => String(a || "").replace(/\.reuse\b/g, "").replace(/[\s;]/g, "") ===
    String(b || "").replace(/\.reuse\b/g, "").replace(/[\s;]/g, "");
  function sasstraceSubexpr(pc, sass) {
    const rows = sassInsns(), D = window.AppLive?.artifact?.()?.data;
    if (pc == null || !rows || !D || !Array.isArray(D.parts) || !traceJoinsListing()) return null;
    let g = ST_GROUPS.get(rows);
    if (!g || g.data !== D) {
      const canon = window.SrcStack ? SrcStack.canonParts(D) : new Map(), by = new Map();
      rows.forEach((x, j) => {
        if (!x || x.label != null || x.part == null) return;
        const key = canon.has(x.part) ? canon.get(x.part) : x.part;
        const list = by.get(key);
        if (list) list.push(j); else by.set(key, [j]);
      });
      g = { data: D, canon, by, lists: new Map(), memo: new Map(), rowOf: new Map() };
      ST_GROUPS.set(rows, g);
    }
    if (!g.rowOf.has(pc)) g.rowOf.set(pc, sassRowIndexOfPc(pc));   // a linear scan: once per pc
    const i = g.rowOf.get(pc), ins = i != null ? rows[i] : null;
    if (!ins || (sass != null && !sameText(ins.sass, sass))) return null;
    if (!g.memo.has(i)) {
      const src = window.AppLive?.rowSource?.(ins) || null;
      if (ins.part == null) { g.memo.set(i, src ? { part: null, src, i } : null); return g.memo.get(i); }
      const key = g.canon.has(ins.part) ? g.canon.get(ins.part) : ins.part, list = g.by.get(key) || [i];
      if (!g.lists.has(key)) g.lists.set(key, list.map((j) => ({ pc: rows[j].addr, sass: rows[j].sass })));
      let lo = 0, hi = list.length - 1;                 // the listing order is ascending: its rank by halving
      while (lo < hi) { const mid = (lo + hi) >> 1; if (list[mid] < i) lo = mid + 1; else hi = mid; }
      const part = D.parts[ins.part] || {};
      g.memo.set(i, { part: ins.part, text: part.text || "", dtype: part.dtype || null,
                      k: lo + 1, n: list.length, rows: g.lists.get(key), src, i });
    }
    return g.memo.get(i);
  }
  // The source pane follows a trace row to its SASS row's source, as a click on that row lights it (lightRowSource: its
  // sub-expression, else its source line). A hover, under hover jump, moves the panes as a SASS row's hover does and,
  // like it, leaves a selection alone; a pick or a register-state link ("link") is a new selection: a selected SASS
  // row lets go, and it highlights as one. The trace's own jump button (trace.jumpSource, "trace" to the jump hub,
  // Panes.jumpOnHover) decides as the SASS pane's decides for its rows: hover jump joins on a hover, select jump only
  // on a pick, and no jump lights the source on a pick without moving a pane. A link always jumps.
  function sasstraceSource(info, how) {
    if (!window.Panes || !Panes.highlightPart || !window.KSettings) return;
    if (how === "hover" && !(Panes.jumpOnHover && Panes.jumpOnHover("trace"))) return;
    const sub = info ? sasstraceSubexpr(info.pc, info.sass) : null;
    const A = window.AppLive, held = how === "hover" && Panes.pinActive && Panes.pinActive();
    if (sub && !held) {
      if (how !== "hover" && Panes.pinActive?.() && Panes.unpin) Panes.unpin();
      VIEW.STSRC = sub.part; VIEW.STLINE = sub.part == null ? sub.src.key : null;
      lightRowSource(sub.i, how === "hover" ? { from: "trace" }
        : how === "link" ? { force: true, jump: true, from: "trace" } : { force: true, pick: true, from: "trace" });
    } else if (how === "hover") {
      if (VIEW.STSRC != null) { VIEW.STSRC = null; Panes.highlightPart(null); }
      if (VIEW.STLINE != null && !held) { VIEW.STLINE = null; if (A && A.lightLine) A.lightLine(null); }
    }
  }
  function sasstraceLight(info, hover) {
    if (!window.Panes) return;
    if (hover && pinHeld()) info = null;           // under a pin a hover only clears its own light
    sasstraceSource(info, hover ? "hover" : "pick");
    const sticky = !hover;
    const pc = info && traceJoinsListing() ? info.pc : null;
    if (window.SassFlow && SassFlow.setKtimeFocus)
      SassFlow.setKtimeFocus(pc != null ? { waiter: { pc }, producers: [], cls: "other" } : null,
                             { sticky });
    // the trace's jump: a hover may move the listing only with hover jump, a pick unless there is no jump; otherwise
    // the row lights where it is, since rowFor would move a windowed listing to it
    const moves = sticky ? !(Panes.jumpFollows && !Panes.jumpFollows("trace"))
      : !(Panes.jumpOnHover && !Panes.jumpOnHover("trace"));
    if (pc == null || !Panes.rowFor || !moves) return;
    const i = sassRowIndexOfPc(pc);
    if (i == null) return;
    const r = Panes.rowFor("#sass", i);
    if (r && sticky && Panes.scrollIntoBand) Panes.scrollIntoBand($("sassPane"), [r]);
  }
  function wireSassTraceRuns() {
    const el = $("stRuns");
    if (!el) return;
    el.addEventListener("change", (e) => {
      if (e.target.matches(".op-strun-select") && e.target.value && VIEW.STLOAD) VIEW.STLOAD(e.target.value);
    });
  }
  function paintSassTraceRuns() {
    const el = $("stRuns");
    if (!el) return;
    // each entry keeps its short headline, the chosen one too, as the Warp timeline's do
    keepFocusIn(el, () => {
      el.innerHTML = runPickerHtml({ id: "stRunSelect", cls: "op-strun-select", label: "Stored runs",
        aria: "Choose a stored SASS trace", entries: pickerEntries("sasstrace", VIEW.STRUNS), current: VIEW.STRUNID,
        head: (r) => sassTraceShortHead(r.headline || r.verdict) })
        // another version's capture: the button that opens that version (its capture line says "other build")
        + otherBuildHtml("sasstrace", CUR.sasstrace && CUR.sasstrace.doc ? CUR.sasstrace.run_id : null, el);
    });
  }
  // "CRASH · 160 records", "268 records"; "" when it holds neither.
  function sassTraceShortHead(h) {
    h = String(h || "");
    const stop = storedStop(h), m = /(\d+) record\(s\) from/.exec(h);
    return [stop, m ? m[1] + (m[1] === "1" ? " record" : " records") : ""].filter(Boolean).join(" · ");
  }
  function setSassTraceRuns(runs, opts) {
    if (!captureCurrent(opts?.capture)) return false;
    runs = lookFilter("sasstrace", runs);   // a look lists only its own state's runs
    VIEW.STRUNS = Array.isArray(runs) ? runs.slice() : [];
    VIEW.STLOAD = (opts && typeof opts.onLoad === "function") ? opts.onLoad : VIEW.STLOAD;
    if (opts && "current" in opts) VIEW.STRUNID = opts.current || null;
    if (opts && "name" in opts) VIEW.STRUNS_NAME = opts.name || null;
    paintSassTraceRuns();
    sasstraceAutoLoad();
    if (VIEW.ST && !(CUR.sasstrace && CUR.sasstrace.doc)) { try { VIEW.ST.render(); } catch (e) {} }
  }
  // First visit (docs/TUTORIAL_BUNDLES.md: a recorded demo opens with every pane filled): with no capture of the function on screen,
  // open the newest stored one of that function, once per run. Another function's is listed, never opened.
  function sasstraceAutoLoad() {
    if (VIEW.TAB !== "sasstrace" || typeof VIEW.STLOAD !== "function" || !VIEW.STRUNS.length) return;
    const fn = $("func") ? $("func").value : null;
    const on = CUR.sasstrace && CUR.sasstrace.doc ? (CUR.sasstrace.ctx || {}) : null;
    if (!fn || (on && on.fn === fn && (VIEW.STRUNS_NAME == null || on.name === VIEW.STRUNS_NAME))) return;
    const run = VIEW.STRUNS.find(r => r && r.run_id && r.function === fn);
    const key = (VIEW.STRUNS_NAME || "") + "\u00b7" + fn + "\u00b7" + (run && run.run_id);
    if (!run) return;
    const capture = beginRead("sasstrace", { once: true, key });
    if (!capture) return;
    const done = (r) => {
      if (ownerOf(capture) !== selectedResults) return;
      const shown = CUR.sasstrace && CUR.sasstrace.doc && CUR.sasstrace.run_id === run.run_id;
      finishRead(capture, !shown);
      if (VIEW.ST && !(CUR.sasstrace && CUR.sasstrace.doc)) VIEW.ST.render();
    };
    if (VIEW.ST) VIEW.ST.render();
    Promise.resolve().then(() => VIEW.STLOAD(run.run_id, { auto: true, capture })).then(done, () => done(null));
  }
  // The empty tab: the stored captures it can open, and why capturing is off.
  function sasstraceEmptyHtml() {
    if (selectedResults.reads.get("sasstrace")?.pending) return KElapsed.wait("loading the stored SASS trace…", selectedResults.reads.get("sasstrace").capture.startedAt);
    const why = verbWhy("sass_trace");
    const capture = (typeof cpuNow === "function" && cpuNow()) ? "" : why ? `capturing a new one ${esc(why)}.`
      : `<b>Capture SASS trace</b> to record register writes.`;
    if (CRASH_FAIL) return crashOfferNow();          // a capture that crashed: its way forward, said once
    if (VIEW.STRUNS.length)
      return `<b>No SASS trace on screen.</b> Pick one of the ${VIEW.STRUNS.length} stored`
        + ` capture${VIEW.STRUNS.length > 1 ? "s" : ""} above` + (capture ? "; " + capture : ".");
    return `<b>No SASS trace yet.</b> ` + capture;
  }
  function sasstraceOf(payload) {
    const d = payload && payload.sasstrace;
    return d && typeof d === "object" && String(d.schema || "").indexOf("kernelscope/sasstrace@") === 0 ? d : null;
  }
  function sasstraceVerdictLine(payload, c) {
    const d = sasstraceOf(payload);
    if (!d) {
      if (window.Boundary && Boundary.gpuLimitCut(payload)) return Boundary.gpuLimitHtml(payload);
      const stage = failWord(payload, "SASS trace failed");
      return `<span class="badge bad">${esc(stage)}</span> <span class="se-reason">${esc((payload && payload.error) || "server unreachable")}</span>`;
    }
    // the counts are the tab's summary line and the Overview card's, said there once; the line keeps a stop
    // (CRASH, HANG) on its face and the whole headline in the hover
    const h = plainWords((d.summary || {}).headline || ""), stop = storedStop(h);
    return `<a href="#" class="op-chip" data-tab="sasstrace" title="${esc(h)}"><span class="badge ok">SASS trace &#10003;</span>` +
      (stop ? ` <b class="rc-stale">${esc(stop)}</b>` : "") + `</a>` +
      (c && c.stale ? ` <span class="badge warn">stale</span>` : "");
  }
  // A checked SASS trace whose kernel faulted or hung read no record (the serve's kernel_stopped); capture mode crash
  // reads them anyway (docs/SASS_TRACE.md §9). The failure offers it as one line and one press, which sets the mode
  // and captures again; the mode never changes without the press, and a capture already in crash mode offers nothing.
  function crashOfferHtml(payload) {
    const how = payload && payload.kernel_stopped;
    const K = window.KSettings;
    if ((how !== "fault" && how !== "hang") || payload.capture_mode === "crash" || !K
        || !K.spec("sasstrace.captureMode") || K.get("sasstrace.captureMode") === "crash") return "";
    // the press captures, so it is grey for as long as the tab's own capture button is (launchpaint.js keeps it so)
    const P = window.LaunchPanel, need = P && P.blocked ? P.blocked("sass_trace") : "";
    const why = need ? "needs " + need : P && P.busyWord && P.busyWord() ? "still " + P.busyWord() : "";
    return `<div class="st-crash-offer"><span>The kernel ${how === "hang" ? "hung" : "faulted"} before its records ` +
      `were read. Capture mode crash reads them anyway.</span> ` +
      `<button type="button" class="se-btn st-crash-go"${why ? ` disabled title="${esc(why)}"` : ""}>` +
      `Use crash mode and rerun</button></div>`;
  }
  // The failure whose offer stands: the Logs tab says it, and so does the SASS trace tab, on its line about the
  // earlier capture or in its empty text (crashOfferNow), each once. A delegated press works through either tab's
  // repaints (sasstrace.js renders its head again on every view change).
  let CRASH_FAIL = null;
  const crashOfferNow = () => (CRASH_FAIL ? crashOfferHtml(CRASH_FAIL) : "");
  function crashRerun() {
    window.KSettings.set("sasstrace.captureMode", "crash");
    // the SASS trace tab's own capture button's press (launchpaint.js paintTabActions)
    if (window.LaunchPanel && LaunchPanel.launch) LaunchPanel.launch("sass_trace", { afterRun: "stay" });
  }
  // The press captures what is on screen now, so the offer goes when that is no longer the subject that failed (the
  // kernel, function, look, build or patch changes, as the wrapped ring's offer does, outputpane.js dropKeepAll), and
  // when the mode is set to crash anywhere else, which leaves nothing to offer.
  const dropCrashOffer = () => {
    CRASH_FAIL = null;
    document.querySelectorAll(".st-crash-offer").forEach((e) => e.remove());
  };
  if (typeof document !== "undefined" && document.addEventListener)
    for (const ev of ["kscope:subject", "kscope:working", "sass-history-changed"]) document.addEventListener(ev, dropCrashOffer);
  // The SASS trace tab repaints its head on every view change, so its press is delegated from the tab's host, once;
  // only while an offer stands, so a button an older paint left behind does nothing.
  function wireCrashPress(host) {
    if (!host || host.dataset.crashPress) return;
    host.dataset.crashPress = "1";
    host.addEventListener("click", (e) => { if (CRASH_FAIL && e.target.closest(".st-crash-go")) crashRerun(); });
  }
  if (typeof window !== "undefined" && window.KSettings && window.KSettings.on)
    window.KSettings.on("sasstrace.captureMode", (v) => { if (v === "crash" && typeof document !== "undefined") dropCrashOffer(); });
  function paintSassTrace(payload, ctx) {
    const c = Object.assign({}, ctx || {});
    const d = sasstraceOf(payload);
    if (!d) {
      const stage = (payload && (payload.code || payload.stage)) || "SASS trace failed";
      const why = (payload && payload.error) || "server unreachable";
      const failHtml = window.Boundary
        ? Boundary.failHtml(payload || { error: "server unreachable" }, "sass_trace",
                            { patched: Number(c.top) > 0 })
        : `<span class="badge bad">${esc(stage)}</span> <span class="se-reason">${esc(why)}</span>` +
          ((payload && payload.hint) ? `<div class="bnd-hint">${esc(payload.hint)}</div>` : "");
      // the press captures the function on screen, so a failure painted after a switch to another one offers nothing
      const now = $("func") ? $("func").value : "";
      const det = tabEl("details"), offer = !c.fn || !now || c.fn === now ? crashOfferHtml(payload) : "";
      CRASH_FAIL = offer ? payload : null;
      if (det) {
        det.innerHTML = keptCardsHtml() +
          `<div class="se-note">${esc(c.fn ? fnShort(c.fn) : "SASS trace")}</div>` + offer + failHtml;
        const go = det.querySelector(".st-crash-go");
        if (go) go.onclick = crashRerun;
      }
      if (offer) wireCrashPress($("stHost"));
      CUR.error = failHtml;
      if (VIEW.ST && CUR.sasstrace) VIEW.ST.setData(CUR.sasstrace.doc, CUR.sasstrace.page,
        { stale: `the last SASS trace failed (${stage}); these records are the EARLIER capture's`, offerHtml: crashOfferNow });
      else if (VIEW.ST && VIEW.ST.render) VIEW.ST.render();      // the empty tab says the offer too
      setVerdict(withDefaultLaunchBadge(payload, sasstraceVerdictLine(payload, c)), "result", "error");
      paintOverview();
      reveal();
      selectTab(pickTab("sass_trace", { sasstrace: !!(CUR.sasstrace && CUR.sasstrace.doc) }));
      return;
    }
    const runId = payload.run_id || c.run_id || null;
    CRASH_FAIL = null;                                // a capture on screen answers the failure
    CUR.sasstrace = { doc: d, page: payload.page || null, ctx: c, run_id: runId, cubin_sha256: payload.cubin_sha256 || null };
    // the user's own replaces the stored one, its version known before it is judged
    if (!c.stored) { VIEW.STORED.sasstrace = null; listFresh("sasstrace", runId, payload); }
    c.stale = sasstraceStaleWhy();
    c.chip = stOtherChip();
    // the tutorial's `seeded` block may sit beside the document; a stored one without it says when it was stored
    const sd = d.seeded || payload.seeded || c.seeded;
    const at = c.stored && !sd ? (c.created_at || payload.created_at || null) : null;
    if (VIEW.ST) VIEW.ST.setData(sd && !d.seeded ? Object.assign({}, d, { seeded: sd })
                       : at ? Object.assign({}, d, { stored_at: at }) : d, payload.page || null,
                       // only a capture this page just made offers to capture again: never a stored or recorded one
                       { stale: c.stale || null, staleChip: c.chip, lost: (!c.stored && !sd && c.keep === live.KEEPGEN && payload.lost) || null,
                         // a saved state's trace from look says whose it is, as the Warp timeline does
                         look: lookTag(payload) || null });
    // the size chip compares its plan with the capture on screen, so a new one sizes again
    paintSassTraceSize();
    if (Array.isArray(payload.runs)) {
      const mine = ofFunction(payload.runs, c.fn || d.function || "");   // as showKtime's
      // the list is this artifact's (as showKtime's), so the automatic read never takes the capture for a missing one
      if (!runId || mine.some((x) => x && x.run_id === runId))
        setSassTraceRuns(mine, { current: runId, name: c.name || payload.name || null });
      else if (window.SassEdit && SassEdit.refreshSassTraceRuns && (VIEW.STRUNID = runId))
        Promise.resolve().then(() => SassEdit.refreshSassTraceRuns()).catch(() => null);
      VIEW.STRUNS_FRESH = true;
    } else VIEW.STRUNID = runId;
    paintSassTraceRuns();
    // a stored capture keeps the line summarising and moves no tab
    if (c.stored) { storedLanded(); paintTabs(); return; }
    // the tab's own load never covers a running op's spinner and cancel, nor pulls the reader back
    if (c.auto == null || !live.VERDICT_BUSY) setVerdict(withDefaultLaunchBadge(payload, sasstraceVerdictLine(payload, c)), "result", "sasstrace");
    paintOverview();
    if (c.auto == null) { reveal(); selectTab(pickTab("sass_trace", { sasstrace: true })); }
  }

  // A note's face is its first sentence; the rest folds behind it.
  // Why the shared capture button is off when it holds `verb`; another tab's verb says nothing about this one.
  function verbWhy(verb) {
    const b = $("opLaunchNow");
    return b && b.dataset.launchVerb === verb && b.disabled && /^needs /.test(b.title || "") ? b.title : null;
  }
  // A cpu-only server captures nothing (panes_base.js cpuOnlyNow): a recorded trace reads as before, with no capture
  // controls and no advice to capture again.
  const cpuNow = () => typeof window !== "undefined" && !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
  // The tab's capture button and why it is off; wireTraceRow repaints the span.
  function traceAgainHtml() {
    return `<span class="op-trace-again">${traceAgainInner()}</span>`;
  }
  function traceAgainInner() {
    if (typeof cpuNow === "function" && cpuNow()) return "";
    const why = verbWhy("trace");
    return why
      ? `Capture ${esc(why)}.`
      : `<b>Capture CUDA trace</b> for the selected warps.`;
  }
  // A value trace of another build than the state on screen (provenance.other_build): labelled, never this state's.
  // `short` (the Overview's narrow card): "other build" on the face, the build it was traced on in the hover.
  function traceOtherChip(pv, short) {
    if (!pv || !pv.other_build) return "";
    return ` <span class="seeded-chip seeded-warn op-trace-other" title="Traced on ` +
      `${esc(pv.version_id || "another build")}, another build: its values may differ.` +
      `${(typeof cpuNow === "function" && cpuNow()) ? "" : " Capture CUDA trace again to see this state's."}">` +
      (short ? "other build" : `traced on ${esc(lookShort(pv.version_id) || "another build")} · other build`) + `</span>`;
  }
  // The view a CUDA trace paint is for: the app's file, function and look (typeof: node harnesses have none).
  const traceKey = () => [typeof loadedFile !== "undefined" ? loadedFile : "", typeof FUNC !== "undefined" ? FUNC : "",
                          typeof LOOK !== "undefined" && LOOK ? LOOK.vid || "" : ""].join("|");
  const otherShown = (t) => !!(t && t.opts && (t.trace ? t.opts.provenance && t.opts.provenance.other_build
                                                       : t.opts.otherBuild && !t.opts.otherBuild.unknown));
  function showTrace(trace, tdiff, partMap, opts) {
    opts = opts || {};
    // Returning to working revalidates its trace first; a loading placeholder carries no replacement data.
    if (opts.loading && selectedResults.resuming && CUR.trace?.trace) return;
    const isNew = trace && trace !== VIEW.lastTraceObj;
    VIEW.lastTraceObj = trace || null;
    // A rebuild reloads the trace and judges it once the new build is known (app_traces.js screen_unknown). Another
    // build's trace is another build's on the new one too, so its card and tab mark stay (`held`) until that verdict,
    // never drawn as loading, then as this build's, then as another build's again.
    const key = traceKey(), was = CUR.trace;
    const wasOther = was && was.key === key
      ? was.held || (otherShown(was) ? { t: was, why: CUR.traceStaleWhy } : null) : null;
    const pv0 = opts.provenance || {};
    const judging = opts.loading || (!!pv0.screen_unknown && pv0.fresh !== true);
    CUR.trace = { trace, tdiff, partMap, opts, key, held: judging ? wasOther : null };
    // a stored trace that does not apply here (its source was re-split, or it is another build's): a chip, not a block
    const ob = opts.provenance && opts.provenance.other_build ? opts.provenance : null;
    // one of another build the reader picked (app_traces.js paintPickedTrace) wears the result tabs' "other build"
    // mark, its Go to beside the picker
    const picked = ob && ob.picked ? otherOfVid(ob.version_id) : null;
    // another build's trace, its values hidden (app_traces.js traceOtherBuild): the build it ran on is offered
    const hid = !trace && opts.otherBuild ? opts.otherBuild : null;
    CUR.traceStaleWhy = opts.loading ? null
      // shown, but captured on another build: its "other build" chip (traceOtherChip) says so in the head
      : trace ? (picked ? otherBuildNote(picked) : ob ? "This CUDA trace was captured on " + (ob.version_id || "another build") +
                       ", not on the state on screen: the values are that build's." +
                       ((typeof cpuNow === "function" && cpuNow()) ? "" : " Capture CUDA trace again to see this state's.") : null)
      : hid ? (hid.unknown ? "Which build is on screen is not known yet, so this CUDA trace of " + hid.version_id +
                             " shows no values."
               : hid.version_id ? "This CUDA trace ran on " + hid.version_id + ", not on the build on screen" +
                                  (hid.state ? " (" + hid.state + ")" : "") + "."
               : "No build is recorded for this CUDA trace, so it shows no values here.")
      : opts.otherState ? String(opts.error || "this CUDA trace is another build's")
      : opts.stale ? (opts.modeSwitch ? "Values hidden: this CUDA trace and the build on screen are of two build modes"
                                      : "Values hidden: the source changed since this CUDA trace was captured") +
        (opts.staleWhy ? " (" + opts.staleWhy + ")" : "") + "." +
        ((typeof cpuNow === "function" && cpuNow()) ? "" : " Capture CUDA trace again for this build's values.")
      : null;
    // a typeof guard: node harnesses lift showTrace bare
    if (typeof paintWaveVs === "function") paintWaveVs();
    const note = $("waveNote"), grid = $("waveGrid"), seeded = $("waveSeeded");
    const pv = opts.provenance && !opts.provenance.fresh ? opts.provenance : null;
    const sd = trace && typeof SeededChip !== "undefined"
      ? SeededChip.of(tdiff, trace, tdiff && tdiff.a_trace, tdiff && tdiff.b_trace, pv) : null;
    const switchTo = (vid) => (typeof switchBuildHtml === "function" && vid ? switchBuildHtml(vid) : "");
    if (seeded) seeded.innerHTML = !trace
      ? (CUR.traceStaleWhy ? staleChip(hid && hid.unknown ? "state unknown · values hidden"
                                       : hid || opts.otherState ? "other build · values hidden"
                                       : opts.modeSwitch ? "other mode · values hidden" : "stale · values hidden",
                                       CUR.traceStaleWhy) + switchTo(hid && !hid.unknown && hid.version_id) : "")
      : (sd ? SeededChip.html(sd) : pv ? provChip({ created_at: pv.created_at }) : "") +
        (picked ? otherBuildChip(picked) : traceOtherChip(opts.provenance) + switchTo(ob && ob.version_id));
    if (!trace) {
      if (VIEW.WF) VIEW.WF.setData(null, null, null);
      if (note) {
        const avail = (opts.available || []).filter(Boolean)
          .map(a => (typeof a === "string" ? { label: a } : a));
        note.style.display = CUR.traceStaleWhy ? "none" : "";
        note.className = "wave-note" + ((opts.stale || opts.error) ? " wave-stale" : "");
        note.innerHTML = opts.loading
          ? KElapsed.wait("loading the CUDA trace for this function…", opts.capture?.startedAt)
          : opts.error
          ? "&#9888; " + esc(opts.error)
          : opts.stale
          ? "&#9888; <b>" + (opts.modeSwitch ? "CUDA trace of another build mode:</b> values hidden. "
                                               : "Stale CUDA trace:</b> source changed; values hidden. ") + traceAgainHtml() +
            (opts.staleWhy ? "<br><span class=\"wave-why\">" + esc(opts.staleWhy) + ".</span>" : "")
          : "<b>No CUDA trace for this function.</b> " +
            (avail.length ? otherTracesHtml(avail, !!opts.onPick) + " " : "") + traceAgainHtml();
        const pick = note.querySelector("#waveOtherTrace");
        if (pick) pick.onchange = () => { if (pick.value !== "") opts.onPick(avail[+pick.value]); };
      }
      if (grid) grid.innerHTML = "";
      paintOverview();
      return;
    }
    if (note) {
      // `note` qualifies the waveform, `error` replaces it. Beside values, each note is a chip on the meta line that
      // opens its words (UI rule 6: no full-width notice row).
      const chips = [];
      // a stored diff of a verbatim and a line-split build's traces (app_traces.js tdiffMixedModes): B's mode, first
      const mm = opts.mixedModes;
      if (mm) chips.push(noteChipHtml("B: " + (mm.b === "verbatim" ? "verbatim" : "line-split") + " build",
                                      esc(String(mm.note))));
      if (opts.note) chips.push(noteChipHtml(opts.noteWord || "note", esc(String(opts.note))));
      if (opts.partial && opts.partial.total > opts.partial.linked) {
        const p = opts.partial, n = p.total - p.linked;
        chips.push(noteChipHtml(`${n} unlinked row${n === 1 ? "" : "s"}`,
          `${esc(String(p.linked))} of ${esc(String(p.total))} rows link to a source line; the other ` +
          `${esc(String(n))} show without one.`));
      }
      if (chips.length) {
        note.style.display = "";
        note.className = "wave-note wave-chips";
        note.innerHTML = chips.join("");
      } else { note.style.display = "none"; note.innerHTML = ""; }
    }
    if (VIEW.WF) VIEW.WF.setData(trace, tdiff || null, partMap || null);
    // A capture made in this page (provenance.fresh) is the reader's own. The paint that spends a capture's one move
    // (app_traces.js updateWavePane, reveal: true) opens the tab; updateWavePane's other paints say false. A caller that
    // says nothing moves it for a new trace object. Unknown provenance counts as stored.
    const fromDisk = !(opts.provenance && opts.provenance.fresh === true);
    if (fromDisk) { storedLanded(); paintTabs(); return; }
    paintOverview();
    if (opts.reveal === true || (isNew && opts.reveal == null)) { reveal(); selectTab(pickTab("trace", { trace: true })); }
  }
  // The empty state's picker of the other stored CUDA traces (app_traces.js traceAvailable), grouped by kernel, each
  // capture named by its function, build, time, GPU and records in the words of the result tabs' Stored runs
  // (ResultEntry.text), so a reader sees which version each is. A pick opens that capture (its kernel and function
  // first); a caller with no onPick lists them only.
  function otherTracesHtml(avail, canPick) {
    const groups = new Map([["this kernel", []]]);
    avail.forEach((a, i) => {
      const g = a.artifact ? "kernel " + a.artifact : "this kernel";
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push([a, i]);
    });
    const r = (a) => a.row || {};
    const option = ([a, i]) => {
      const row = r(a), recs = Number.isInteger(row.records) ? `${row.records.toLocaleString("en-US")} records` : "";
      const words = typeof ResultEntry !== "undefined"
        ? ResultEntry.text({ created_at: row.created_at, gpu: row.gpu, seeded: row.seeded },
          { lead: a.label, vid: row.version_id || "", head: [recs, row.block_trace ? "block trace" : ""].filter(Boolean).join(" · ") })
        : a.label;
      return `<option value="${i}"${canPick && (a.fn || a.artifact_file) ? "" : " disabled"}>${esc(words)}</option>`;
    };
    return `<label for="waveOtherTrace" class="wave-dim">Stored traces of other functions</label> ` +
      `<select id="waveOtherTrace" class="op-waverun-select" aria-label="Open a stored CUDA trace of another function">` +
      // traceAvailable keeps the newest 50, so a full list says the older ones are left out
      `<option value="">Choose one (${avail.length === 50 ? "the newest 50" : avail.length})</option>` +
      [...groups].filter(([, items]) => items.length)
        .map(([g, items]) => `<optgroup label="${esc(g)}">${items.map(option).join("")}</optgroup>`).join("") +
      `</select>`;
  }
  // A note chip: its word, and its words in a popover. A <details> needs no wiring, so it survives the result
  // regions' swap (outputpane.js exchangeResultDOM); a press outside closes it (below).
  const noteChipHtml = (word, wordsHtml) =>
    `<details class="wave-chip"><summary>${esc(word)}</summary><div class="wave-chip-pop">${wordsHtml}</div></details>`;
  const POPS = "details.wave-chip, #waveLegend details";
  const OPEN_POPS = "details.wave-chip[open], #waveLegend details[open]";
  if (typeof document !== "undefined") {
    document.addEventListener("pointerdown", (e) => {
      // the CUDA Trace legend's folds are popovers too (style.css .wave-legend)
      document.querySelectorAll(OPEN_POPS).forEach((d) => { if (!d.contains(e.target)) d.open = false; });
    }, true);
    // The keyboard's ways out of the same popovers. They open in one spot below the meta line, so opening one closes
    // the others: at its summary's click, which a key or a screen reader sends too, before the details opens, so no
    // late toggle event can close the newer one. An Escape closes the open one that shows and keeps the focus on its
    // word, before the page's Escape restores a maximised pane, unless another handler took that Escape already. The
    // focus moving to a control outside closes it. A press on its own text moves the focus to no control: onto the
    // body, or onto #ksMain (tabindex -1, which takes a press on plain content; focusrule.js counts it as the body).
    const atRest = (el) => !el || el === document.body || el.id === "ksMain";
    let opens = 0;                      // summary clicks that opened a popover, for the focus check below
    const isEl = (t) => !!t && typeof t.closest === "function";
    // On the window, still in the capture phase before the details opens: the Node harnesses' window takes no
    // listeners, and they hand the document's first click listener to outputpane.js's switch buttons.
    window.addEventListener?.("click", (e) => {
      const s = isEl(e.target) ? e.target.closest("summary") : null;
      const d = s && s.parentElement;
      if (!d || d.open || !d.matches(POPS)) return;
      opens++;
      document.querySelectorAll(OPEN_POPS).forEach((o) => { if (o !== d && !o.contains(d)) o.open = false; });
    }, true);
    document.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || e.defaultPrevented || !isEl(e.target)) return;
      // a press on a popover's own text leaves the focus at rest, so an Escape from there closes the open one that
      // shows; one left open in a pane hidden since takes no Escape, which goes on to the page
      const d = e.target.closest(OPEN_POPS) || (atRest(e.target)
        ? [...document.querySelectorAll(OPEN_POPS)].find((o) => o.checkVisibility()) : null);
      if (!d) return;
      e.preventDefault();
      e.stopPropagation();
      d.open = false;
      d.querySelector("summary")?.focus();
    }, true);
    // The focus landing on a control outside an open popover closes it, wherever the focus came from: the popover
    // itself, or the body or #ksMain after a press on its text. It is decided a task later, so that no details closes
    // in the middle of the press that moved the focus (inside its mousedown), and not at all once a summary's click
    // has opened a popover since, because that click closed the others itself. Only the popovers open when the focus
    // moved can close, and the window or the find bar giving the focus back to the control that had it is no move.
    let lastIn = null, away = false;
    // the window's own blur (element blurs do not bubble); the Node harnesses' window has no listeners
    window.addEventListener?.("blur", () => { away = true; });
    document.addEventListener("focusin", (e) => {
      const back = away && e.target === lastIn;
      away = false;
      lastIn = e.target;
      if (back) return;
      const seen = opens, open = [...document.querySelectorAll(OPEN_POPS)];
      if (!open.length) return;
      setTimeout(() => {
        const at = document.activeElement;
        if (seen !== opens || atRest(at)) return;
        open.forEach((d) => { if (d.open && !d.contains(at)) d.open = false; });
      });
    });
  }
  // The capture row (trace warps, loop iterations, CUDA ops, on lines) goes on a cpu-only server, and the "capture
  // again" words follow the shared capture button (#opLaunchNow, first on this tab's head) while it holds this verb.
  function wireTraceRow(ln) {
    if (!ln || !window.MutationObserver) return;
    const row = $("edWarp")?.closest(".op-wavenext");
    const sync = () => {
      const cpu = typeof cpuNow === "function" && cpuNow();
      if (row && (cpu || row.dataset.cpuHid)) {
        row.hidden = cpu;
        row.style.display = cpu ? "none" : "";
        if (cpu) row.dataset.cpuHid = "1"; else delete row.dataset.cpuHid;
      }
      if (VIEW.ST && !(CUR.sasstrace && CUR.sasstrace.doc)) { try { VIEW.ST.render(); } catch (e) {} }
      if (ln.dataset.launchVerb !== "trace") return;
      document.querySelectorAll("#waveNote .op-trace-again").forEach(e => { e.innerHTML = traceAgainInner(); });
    };
    new MutationObserver(sync).observe(ln, { attributes: true,
      attributeFilter: ["disabled", "title", "data-launch-verb"] });
    document.addEventListener("kscope:status", sync);
    sync();
  }
  function paintTraceResult(p, ctx) {
    const c = Object.assign({}, ctx || {});
    CUR.traceRes = p;
    // the run on screen when this trace landed: a trace that rides a run lands after it, and only that run's
    // result shows its block check (outputpane_render.js ovResultHtml)
    CUR.traceResRun = (CUR.run && CUR.run.run_id) || null;
    CUR.traceCtx = c;
    CUR.stdoutSrc = "trace";     // the trace result paints the stdout tab
    const det = tabEl("details"), sd = tabEl("stdout");
    if (p && p.ok === true) {
      if (det) det.innerHTML = keptCardsHtml() + traceDetailsHtml(p, c);
      if (sd) sd.innerHTML = (p.kernels || []).map(k => stdoutHtml(k.stdout, k.kernel)).join("");
    } else if (det) {
      det.innerHTML = keptCardsHtml() +
        `<span class="badge bad">${esc((p && p.stage) || "trace failed")}</span> ` +
        `<span class="se-reason">${esc((p && p.error) || "")}</span>` +
        ((p && p.hint) ? (window.Boundary ? Boundary.hintHtml(p.hint, p) : `<div class="bnd-hint">${esc(p.hint)}</div>`) : "") +
        e2eBarHtml(c);
    }
    setVerdict(withDefaultLaunchBadge(p, traceVerdictLine(p, c)), "result", "trace");
    paintOverview();
    reveal();
    // the waveform lands via app.js updateWavePane -> showTrace
    if (!p || p.ok !== true) revealResult("details");
    else if (!c.tracePrepared) prepareTraceResult(p, c);
  }
  function prepareTraceResult(p, c) {
    if (!p?.ok || c?.project || !window.AppLive?.refreshTraces) return false;
    const capture = beginRead("traceRefresh", {result: "trace"});
    const kernels = p.kernels || [];
    const files = kernels.flatMap(k => k.file ? [k.file] : Object.values(k.sides || {}).map(s => s.file).filter(Boolean));
    selectedResults.view.traceRefresh = AppLive.refreshTraces(files, kernels, capture)
      .catch(() => null).finally(() => finishRead(capture));
    return true;
  }

  // Only while no timed run is shown: a refused or untimed run does not replace it.
  function storedTimingLive() {
    return TIMING.storedShown(CUR);
  }
  // A seeded bench-ledger entry (ms) as the run the Timing card reads (us), marked `stored`.
  function storedTimingRun(e, ctx) {
    const c = typeof ctx === "string" ? { key: ctx } : (ctx || {});
    const n = (v) => typeof v === "number" && Number.isFinite(v);
    const us = (k) => n(e[k]) ? e[k] * 1000 : undefined;
    const b = { median_us: n(e.median_us) ? e.median_us : us("median_ms"), mean_us: us("mean_ms"),
                min_us: us("min_ms"), max_us: us("max_ms"), stddev_us: us("stddev_ms"),
                iqr_us: us("iqr_ms"), mean_ci95_us: us("mean_ci95_ms"),
                cv: n(e.cv) ? e.cv : undefined, iters: n(e.n) ? e.n : undefined,
                l2_mode: typeof e.l2 === "string" ? e.l2 : undefined };
    Object.keys(b).forEach((k) => { if (b[k] === undefined) delete b[k]; });
    const held = typeof e.timing_withheld === "string" ? e.timing_withheld
      : e.outcome === "timing_withheld" ? "the run's timing was withheld" : null;
    // The ledger launch key omits empty argument lists; only a row whose producer saw every parameter restores them.
    const launch = e.sol_args_recorded === true && e.launch
      ? { ...e.launch, counts: e.launch.counts ?? [], scalars: e.launch.scalars ?? [] }
      : e.launch || null;
    // a phased row (its subject's phased part, timing_verdict.row_subject) and its power summary, as a reply's timing
    // carries them, so the card labels a phased time and shows its power
    const phased = typeof e.phased === "string" && e.phased && e.phased !== "off" ? e.phased : null;
    if (phased && !held) b.phased = { subject: phased };
    const pw = e.power && typeof e.power === "object" ? e.power : null;
    // the side a Compare's or a pair's row timed, which its stored payloads are kept under (power_get's side)
    const side = e.mode === "compare" && (e.side === "original" || e.side === "patched") ? e.side
      : e.pair_id && (e.pair_side === "a" || e.pair_side === "b") ? e.pair_side : null;
    // `picked`: a row the reader chose to show in the Bench ledger card, which stands over a timed run of theirs
    return { ok: true, stored: true, mode: "single", name: c.name || null, ...(side ? { stored_side: side } : {}),
             ...(c.picked ? { picked: true } : {}),
             ...(e.outcome ? { outcome: e.outcome } : {}),
             ...(held ? { timing_withheld: held } : {}),
             ...(pw || phased ? { timing: { ...(pw ? { power: pw } : {}), ...(phased ? { phased } : {}) } } : {}),
             // only a timed run of this subject replaces it
             key: c.key || String(c.name || "") + " \u00b7 " + String(c.fn || e.function || ""),
             function: e.function || c.fn || null, run_id: e.run_id || (side === "a" || side === "b" ? e.pair_id : null) || null,
             patch_id: e.patch_id || 0, version_id: e.version_id || null, launch,
             // the cubin it timed, which Timing's speed of light matches a profile against (timingpane.js buildOf)
             ...(typeof e.cubin_sha256 === "string" && e.cubin_sha256 ? { cubin_sha256: e.cubin_sha256 } : {}),
             // UTC with its Z, so every reader converts it (a bare UTC stamp read as local time)
             created_at: n(e.t) ? new Date(e.t * 1000).toISOString().replace(/\.\d+Z$/, "Z") : null,
             // a requested pool is no evidence of the GPU that ran this row
             execution: { gpu: { device_name: e.device_name || null, uuid: e.gpu_uuid || null,
                                 gpu_type_requested: e.gpu_type || null },
                          // a row stored on a removed MPS partition keeps its marker, so speed of light refuses it
                          ...(e.unsafe_mps_exec != null ? { unsafe_mps_exec: e.unsafe_mps_exec } : {}) },
             benchmark: held ? { withheld: held } : b, seeded: e.seeded || null };
  }
  // While the loader's question is out the empty card says "loading timings…".
  function setTimingLoading(on, ctx) {
    if (!captureCurrent(ctx?.capture)) return;
    if (ctx?.clear) CUR.storedTiming = null;
    on = !!on;
    if (CUR.timingLoading === on && !ctx?.clear) return;
    if (CUR.timingLoading !== on) CUR.timingLoadingAt = on ? performance.now() : null;
    CUR.timingLoading = on;
    paintOverview();
    paintTiming();
  }
  // A row the reader shows from the Bench ledger (`ctx.picked`) stands over the card's own run, the newest stored time
  // of this build or a timed run of theirs, which CUR.timingBack keeps. Show on the row of the card's own run, or the
  // stored line's "back to newest" (`ctx.back`), puts that run back. (A slot of its own, never a field of the shown
  // run: a run holding the run before it nests without end for the wait scan, scripts/check_waits.py.)
  function paintStoredTiming(entry, ctx) {
    CUR.timingLoading = false; CUR.timingLoadingAt = null;
    const was = CUR.storedTiming, back = was && was.picked ? CUR.timingBack || null : was;
    let st = entry ? storedTimingRun(entry, ctx) : ctx && ctx.back ? back : null;
    if (st && st.picked) {
      const own = back || (TIMING.runTimed(CUR.run) && CUR.runKey === st.key ? CUR.run : null);
      if (own && own.run_id === st.run_id && (!own.stored_side || own.stored_side === st.stored_side)) st = back;
      else CUR.timingBack = back;
    }
    // a reply landing after a timed run of yours on this subject is superseded for good
    CUR.storedTiming = st && !st.picked && VIEW.STORED.timedRun && VIEW.STORED.key === st.key ? null : st;
    // A seeded recording says so once in a strip; only an answer retracts it. acceptResult hands every call a ctx:
    // the loader's answer names its kernel, its clear-at-once call (sassedit.js setKernel) names none.
    if (window.SeededBanner) {
      if (CUR.storedTiming && CUR.storedTiming.seeded) SeededBanner.note(CUR.storedTiming.seeded, "timing");
      else if (ctx && ctx.name) SeededBanner.retract("timing");
    }
    paintOverview();
    paintTiming();
    // The reader may answer after the arrival painted its line: repaint it with the median chip.
    if (VIEW.STORED.landed) paintStoredVerdict();
    paintTabs();
  }
  // Stored captures (docs/OUTPUT_PANE.md): a first visit opens each tab on its newest capture of the function on
  // screen, with one provenance chip (seededchip.js); the user's own capture replaces it. One `runs` listing says
  // which kinds exist, and the big documents are read on the way into their tab.

  // "recorded on B300" for a tutorial recording, "stored · <when>" for another stored capture, else "".
  function provChip(o) {
    const base = typeof SeededChip !== "undefined" ? SeededChip.provHtml(o) : "";
    // which state a stored row measured; a recording names its build itself
    const m = o && !o.seeded && (o.state_match === "exact" || o.state_match === "probable")
      ? o.state_match : null;
    return base + (m ? ` <span class="ov-look-m ov-look-${m}" title="${m === "exact"
      ? "this state's own build"
      : "recorded for this state, but with no cubin hash to prove it"}">${m}</span>` : "") +
      lookTag(o);
  }
  // The one label the stored verdict line leads with, or null when its captures differ.
  function storedOneLabel(s) {
    if (!s || typeof s !== "object") return null;
    const rows = [s.run, s.timing && s.timing.benchmark && s.timing.benchmark.median_us > 0 ? s.timing : null,
                  s.profile && s.profile.ok === true ? s.profile : null, s.ktime, s.sasstrace, s.trace].filter(Boolean);
    const provs = rows.map((x) => provWords(x));
    // the hovers too: two H100 recordings of different days share the words, and a tab chip hidden under the line
    // would lose its own date
    const hovers = rows.map((x) => (typeof SeededChip !== "undefined" && SeededChip.of(x) ? SeededChip.title(SeededChip.of(x)) : null));
    return provs.length && provs[0] && provs.every((v) => v === provs[0]) && hovers.every((h) => h === hovers[0])
      ? provs[0] : null;
  }
  const provWords = (o) => (typeof SeededChip !== "undefined" ? SeededChip.provLabel(o) : null);
  // A server sentence for a reader (SassTrace.plainCounts); as written where sasstrace.js is not loaded.
  function plainWords(s) {
    return typeof SassTrace !== "undefined" && SassTrace.plainCounts
      ? SassTrace.plainCounts(s) : String(s == null ? "" : s);
  }
  function storedStop(headline) {
    const m = /^(CRASH|HANG|DEADLOCK(?:\+LIVELOCK)?|LIVELOCK)\b/.exec(String(headline || ""));
    return m ? m[1] : "";
  }
  // A stored run's index row as the verdict chip and its hover; the Overview card reads the same words.
  function storedRunWords(rn) {
    const mode = String(rn.kind || "").split("/")[1] || "";
    const v = String(rn.verdict || "");
    const bad = rn.ok === false || /\bFAIL\b|not evaluated|UNVERIFIED/.test(v);
    const word = rn.ok === false ? "FAILED" : rn.ok === true ? "ok" : "?";
    const chip = (v && rn.ok !== false ? esc(plainWords(v.split(";")[0]).replace(/\s+tier \d+\b/, "").slice(0, 48))
                  : "last run " + (bad ? `<span class="rc-stale">${esc(word)}</span>` : esc(word)));
    const tip = ["the last run of this kernel" + (mode ? " (" + mode + ")" : "") + ": " +
                 (rn.ok === false ? "it failed" : "it ran") + (v ? "; " + v.replace(/\s+tier \d+\b/, "") : ""),
                 rn.run_id ? "run " + rn.run_id : ""].filter(Boolean).join(" · ");
    return { chip, tip, bad, mode, word };
  }
  // by the moment each stamp names: a UTC stamp and an older zone-less one compare as times
  function newestRun(runs, fn) {
    let best = null;
    for (const r of Array.isArray(runs) ? runs : [])
      if (r && r.run_id && r.function === fn &&
          (!best || whenMs(r.created_at) > whenMs(best.created_at))) best = r;
    return best;
  }
  // After a rebuild (another arch, or an edit) the stored line once led with "recorded on H100 · last run
  // ok", which read as this build's numbers: an amber "other build" chip after the label says they are not. It reads
  // the serve's own state_match for each stored kind the line shows (the run, and with it its timing, ktime, the
  // SASS trace, the profile), never a live capture's staleness, which says nothing about another build.
  const STORED_LOOK_KIND = { run: "sassrun", timing: "sassrun", ktime: "ktime", sasstrace: "sasstrace",
                             profile: "profile" };
  // The last read's entries its listing called another build's, while a re-read of the same subject is out.
  function prevOther(key) {
    const st = VIEW.STORED, p = st.prev, out = {};
    if (st.landed || !p || p.key !== key || !p.lookTop) return out;
    for (const k of ["run", "ktime", "sasstrace"]) {
      const row = p.lookTop[STORED_LOOK_KIND[k]];
      if (p[k] && row && row.state_match === "other_build") out[k] = p[k];
    }
    return out;
  }
  function storedTop() {
    const st = VIEW && VIEW.STORED;
    return st && (st.lookTop || (!st.landed && st.prev && st.prev.key === st.key ? st.prev.lookTop : null));
  }
  function storedOtherWhy(s) {
    const st = VIEW && VIEW.STORED, v = typeof STATEV === "function" ? STATEV() : null;
    const top = storedTop();
    if (!v || st.look !== v || !top || !s) return "";
    const other = Object.keys(STORED_LOOK_KIND).some((k) => s[k] &&
      top[STORED_LOOK_KIND[k]] && top[STORED_LOOK_KIND[k]].state_match === "other_build");
    return other ? `These recordings are of another build than ${lookShort(v)}, so their numbers describe ` +
      "that build. Run or capture again to measure this one." : "";
  }
  // The build those recordings ran on, when this server holds it (the line's Switch to that build), else null.
  function storedOtherVid(s) {
    const top = storedTop();
    if (!storedOtherWhy(s) || typeof switchBuildHtml !== "function") return null;
    for (const k of Object.keys(STORED_LOOK_KIND)) {
      const r = s[k] && top[STORED_LOOK_KIND[k]];
      if (r && r.state_match === "other_build") {
        // only the build the recording measured (OutputPane.measured): a patched one names its unpatched base too
        const v = vidsOf(r).find((x) => typeof measured === "function" && measured(r, x) && switchBuildHtml(x));
        if (v) return v;
      }
    }
    return null;
  }
  // The stored-only verdict line: the label once (or "stored captures"), one chip per kind; null with nothing stored.
  // `other`: storedOtherWhy's reason, said once after the label; `otherVid`: storedOtherVid, the build offered at the
  // end of the line. Its painters pass them, so this stays pure.
  function storedVerdictLine(s, other, otherVid) {
    if (!s || typeof s !== "object") return null;
    const parts = [];
    const stop = (h) => (storedStop(h) ? ` <span class="rc-stale">${esc(storedStop(h))}</span>` : "");
    const t = s.timing, p = s.profile, k = s.ktime, st = s.sasstrace, tr = s.trace, rn = s.run;
    // a capture of another version the reader picked wears its "other build" chip on its own kind's chip
    const otherOf = (x) => (x.other ? " " + staleChip("other build", otherBuildNote(x.other)) : "");
    if (rn) parts.push(["overview", storedRunWords(rn).chip, rn, storedRunWords(rn).tip]);
    if (t && t.benchmark && t.benchmark.median_us > 0)
      parts.push(["timing", `median <b>${esc(fmtUs(t.benchmark.median_us))}</b>` + otherOf(t), t,
        `Kernel time: the median of ${t.benchmark.iters || "many"} timed launches (GPU events)`]);
    if (p && p.ok === true) {
      const ns = ((p.ncu || {}).summary || {}).duration_ns;
      parts.push(["profile", (typeof ns === "number" ? `NCU <b>${esc(fmtDurNs(ns))}</b>` : "NCU profile") + otherOf(p), p,
        "Nsight Compute: the duration of one profiled launch"]);
    }
    if (k) parts.push(["ktime", "Warp timeline" + stop(k.headline) + otherOf(k), k, k.headline || ""]);
    if (tr) parts.push(["waveform", "CUDA trace" + otherOf(tr), tr, "the value of every source sub-expression"]);
    if (st) parts.push(["sasstrace", "SASS trace" + stop(st.headline) + otherOf(st), st, st.headline || ""]);
    if (!parts.length) return null;
    const provs = parts.map((x) => provWords(x[2]));
    // the hovers too, as storedOneLabel: two recordings of one GPU on two days share the words, not the date
    const hovers = parts.map((x) => (typeof SeededChip !== "undefined" && SeededChip.of(x[2]) ? SeededChip.title(SeededChip.of(x[2])) : null));
    const one = provs[0] && provs.every((v) => v && v === provs[0]) && hovers.every((h) => h === hovers[0]);
    const head = one ? provChip(parts[0][2])
      : `<span class="seeded-chip seeded-stored" title="Captures read back from disk: nothing ran on a GPU just now. ` +
        `Your own run or capture replaces them.">stored captures</span>`;
    // a label that already says "different build" is the line's one word for it; its hover says the rest
    const said = other && !(one && provs[0].includes("different build"))
      ? " &middot; " + staleChip("other build", other) : "";
    return head + said + " &middot; " + parts.map(([tab, html, , tip]) => {
      const title = tip || "";
      return `<a href="#" class="op-chip" data-tab="${tab}"${title ? ` title="${esc(title)}"` : ""}>${html}</a>`;
    }).join(" &middot; ") + (other && otherVid && typeof switchBuildHtml === "function" ? switchBuildHtml(otherVid) : "");
  }

  // What this subject shows from disk, kind by kind, minus kinds the user captured; CUR.storedTiming is a run.
  function storedSummary() {
    const key = VIEW.STORED.key, out = {};
    if (!key) return out;
    // a re-read of the same subject (a state move) shows the last read's recordings of another build until its own
    // land: another build's then, another build's now (storedOtherWhy keeps their label from the last read)
    const P = prevOther(key);
    const mineRun = !!(CUR.run && CUR.runKey === key);   // a run of yours, this subject
    const stt = storedTimingLive();
    if (stt && stt.key === key && !mineRun) out.timing = Object.assign({}, stt, { other: timingOther(stt) });
    if ((VIEW.STORED.run || P.run) && !mineRun) out.run = VIEW.STORED.run || P.run;
    if (CUR.profile && CUR.profile.stored && CUR.profileKey === key)
      out.profile = Object.assign({}, CUR.profile, { other: otherVersionOf("profile", CUR.profile.run_id) });
    const kc = CUR.ktimeCtx || {};
    if (CUR.ktime && CUR.ktimeKey === key) {
      if (kc.stored) out.ktime = { headline: ((CUR.ktime.summary || {}).headline) || "",
                                   seeded: kc.seeded, created_at: kc.created_at,
                                   other: otherVersionOf("ktime", CUR.ktimeRun) };
    } else if (VIEW.STORED.ktime || P.ktime) out.ktime = VIEW.STORED.ktime || P.ktime;
    const sc = (CUR.sasstrace && CUR.sasstrace.ctx) || {};
    if (CUR.sasstrace && CUR.sasstrace.doc && subjKey(sc.name, sc.fn) === key) {
      if (sc.stored) out.sasstrace = { headline: ((CUR.sasstrace.doc.summary || {}).headline) || "",
                                       seeded: sc.seeded, created_at: sc.created_at,
                                       other: otherVersionOf("sasstrace", CUR.sasstrace.run_id) };
    } else if (VIEW.STORED.sasstrace || P.sasstrace) out.sasstrace = VIEW.STORED.sasstrace || P.sasstrace;
    const tw = CUR.trace && (CUR.trace.held ? CUR.trace.held.t : CUR.trace);
    const tp = tw && tw.trace && (tw.opts || {}).provenance;
    if (tp && !tp.fresh && (tp.seeded || tp.created_at))
      out.trace = tp.picked && tp.other_build ? Object.assign({}, tp, { other: otherOfVid(tp.version_id) }) : tp;
    return out;
  }
  // Never over a result, a spinner or an error: those are what the reader just did.
  function paintStoredVerdict() {
    if (live.VERDICT_BUSY) return;
    const key = VIEW.STORED.key, v = selectedResults.verdict, result = v?.kind === "result";
    if (result && v.key === key) return;
    // A result shows on its own subject only: A's never reads as B's. Each subject's line is set aside while another
    // is on screen and comes back with it, as long as the capture it reports is still the one held: one dropped or
    // replaced since leaves the resting line, and its entry goes, so the map holds only lines that can come back.
    // An error reports no capture, so its line stays until a later line of its own subject replaces it.
    const held = (l) => l.source === "error" || (!!l.cap && CUR[verdictSlot(l.source)] === l.cap);
    if (result) VIEW.AWAY.set(v.key, { html: v.html, source: v.source, cap: CUR[verdictSlot(v.source)] });
    for (const [k, l] of VIEW.AWAY) if (!held(l)) VIEW.AWAY.delete(k);
    const away = VIEW.AWAY.get(key);
    if (away) {
      VIEW.AWAY.delete(key);
      setVerdict(away.html, "result", away.source);
      return;
    }
    paintResting();
  }
  // A timed run of yours supersedes the stored measurement for good, and drops a ledger reply in flight.
  function storedRunLanded(r) {
    if (!TIMING.runTimed(r)) return;
    // A timed run of yours replaces the recorded timing on screen: no recording now.
    if (CUR.storedTiming && CUR.storedTiming.key === CUR.runKey) {
      CUR.storedTiming = null;
      if (window.SeededBanner) SeededBanner.retract("timing");
    }
    if (VIEW.STORED.key === CUR.runKey) VIEW.STORED.timedRun = true;
  }
  // A stored capture landed: the line keeps summarising, the tab does not move.
  function storedLanded() {
    paintStoredVerdict(); paintOverview(); paintTabs(); paintProfileRuns(); markProfileOther();
    // look mode: the SASS ncu column keys on the look's profile run, whose rows are known now
    if (VIEW.STORED.look && window.AppLive && AppLive.rerenderSass) AppLive.rerenderSass();
  }
  // Nothing of this subject is on the tab yet, and the arrival found one stored.
  function wantsStored(kind, name, fn) {
    const key = subjKey(name, fn);
    if (VIEW.STORED.key !== key || !VIEW.STORED.has || !VIEW.STORED.has[kind]) return false;
    if (kind === "ktime") return !(CUR.ktime && CUR.ktimeKey === key);
    if (kind === "sasstrace") {
      const c = (CUR.sasstrace && CUR.sasstrace.ctx) || {};
      return !(CUR.sasstrace && CUR.sasstrace.doc && subjKey(c.name, c.fn) === key);
    }
    if (kind === "profile") return !hasProfileFor(name, fn);
    return false;
  }
  // A tutorial recording of a patched kernel names the base build it was seeded on. It is the state `look`'s own
  // when its function SASS is this build's byte for byte (seeded.build_match), that base is still the kernel's
  // build and `look` is the saved state of its patch.
  function seededHere(top, look) {
    const A = window.AppLive, pid = Number(top.patch_id) || 0;
    if (top.seeded.build_match !== true || !pid || !A || !A.aliases) return false;
    const al = A.aliases();
    return al["patch:" + top.artifact + ":p" + pid] === look && al["current:" + top.artifact] === top.version_id;
  }
  // A new subject: what was read from disk for the last one goes (the user's own captures stay).
  // `arrival` (a state move of the same subject, outputpane.js followWorking): `prev`, the last read's cards, shown
  // until this read lands; `held`, the stored captures kept on screen, settled when it lands (reconcileHeld).
  async function arriveStored(name, fn, arrival) {
    const key = subjKey(name, fn);
    // a look is another state of the same subject: its stored runs are read again, and so on the way back
    const look = STATEV();
    if (VIEW.STORED.key === key && (VIEW.STORED.look || null) === look) {
      if (arrival) live.reconcileHeld(arrival.held, null);
      return;
    }
    const capture = beginRead("storedIndex");
    const prev = arrival && arrival.prev && arrival.prev.key === key ? arrival.prev : null;
    const rec = VIEW.STORED = { key, look, has: null, ktime: null, sasstrace: null, run: null,
               startedAt: performance.now(), lookRows: null, lookTop: null, lookUnmatched: 0, lookNoServe: false, prev, arrival };
    // an exit before the listing lands settles what was held as no listing would, and drops the last read's cards
    const unheld = () => {
      if (VIEW.STORED !== rec) return;
      rec.prev = null;
      rec.settled = true;         // no listing comes: the resting line may say "no result yet" now
      if (arrival) live.reconcileHeld(arrival.held, null);
      rec.arrival = null;
      arrival = null;
      paintOverview(); paintStoredVerdict();
    };
    // another subject's stored timing goes (this one's may have landed already)
    if (CUR.storedTiming && CUR.storedTiming.key !== key) CUR.storedTiming = null;
    if (VIEW.KTLOADING) { VIEW.KTLOADING = null; paintKtime(); }   // the last subject's "Loading…" goes
    if (CUR.ktime && (CUR.ktimeCtx || {}).stored && CUR.ktimeKey !== key) {
      CUR.ktime = null; CUR.ktimeCtx = null; CUR.ktimeStale = null; CUR.ktimeRun = null;
      paintKtime();
    }
    const sc = (CUR.sasstrace && CUR.sasstrace.ctx) || {};
    // Back on that subject, a stored result dropped here is read again: its `once` read goes with it.
    if (CUR.sasstrace && sc.stored && subjKey(sc.name, sc.fn) !== key) {
      CUR.sasstrace = null; forgetRead("sasstrace");
      if (VIEW.ST) VIEW.ST.setData(null, null, {});
    }
    if (CUR.profile && CUR.profile.stored && CUR.profileKey !== key) {
      CUR.profile = null; CUR.profileKey = ""; CUR.profileVid = null; forgetRead("profile");
      const b = profBody();
      if (b) b.innerHTML = "";
      paintProfileEmpty();
    }
    // the pickers held the last function's runs: picking one switched back
    if (VIEW.kruns.rows.length) setKtimeRuns([], { name: name || null });
    if (VIEW.STRUNS.length) setSassTraceRuns([], { current: null });
    paintTiming(); paintOverview(); paintStoredVerdict();
    if (!name || !fn || !window.Panes || !Panes.probeStatus) return unheld();
    let status = null;
    try { status = await Panes.probeStatus(); } catch (e) { status = null; }
    if (!status && live.LOOKV && captureCurrent(capture)) {          // the serve has not answered: no run index
      VIEW.STORED.lookNoServe = true; VIEW.STORED.lookTop = {}; paintOverview();
    }
    if (!status && !live.LOOKV && captureCurrent(capture)) VIEW.STORED.look = null;
    if (!status && captureCurrent(capture)) return unheld();     // no serve answered: nothing stored
    if (!status || !captureCurrent(capture)) return;
    // The working state is not known on the first load: wait briefly; followWorking starts the state's own arrival.
    if (!live.LOOKV && !workNow() && window.AppLive && AppLive.workingPending &&
        AppLive.workingPending()) {
      for (let i = 0; i < 40 && AppLive.workingPending() && !workNow(); i++) {
        await new Promise((res) => setTimeout(res, 100));
        if (!captureCurrent(capture)) return;
      }
      if (workNow()) return;                // followWorking read this state's runs
      // the state stayed unknown: what is read next is labelled "state unknown", never shown as this state's
      VIEW.STORED.unknown = true;
    }
    // Each kind's newest stored run in one ask, and none once the subject moved on (serve runs {kinds}): it was one
    // listing a kind with up to eight more pages each, one after another. In look mode the reply also holds the looked
    // version's runs of each kind and each kind's newest run of any state.
    const kinds = ["sassrun", "ktime", "sasstrace", "profile"];
    // A refused try is listed as an rf_ row of the failure journal (serve/failed_runs.py): it stored
    // nothing a pane can read, so it never stands for a kind's newest run, nor in front of a tutorial's recording.
    const stored = (x) => !!x && !String(x.run_id || "").startsWith("rf_");
    const listing = await post("runs", Object.assign({ name, function: fn, kinds, format: "json" },
                                                     look ? { version_id: look, rows_limit: 50,
                                                              history: live.LOOKV ? undefined : ["ktime", "sasstrace", "profile"] }
                                                          : {}), capture);
    if (!captureCurrent(capture)) return;
    // no listing (a failed read): nothing is read and no reader is asked for what may not be there
    const got = !!(listing && listing.ok && listing.newest && typeof listing.newest === "object");
    const row = (i) => {
      if (look && VIEW.STORED.lookTop) return VIEW.STORED.lookTop[kinds[i]] || null;
      // the copy's own newest: a run measured from look is that saved state's, and the serve leaves it out
      return got ? listing.newest[kinds[i]] || null : null;
    };
    if (look) {
      VIEW.STORED.lookRows = {};
      VIEW.STORED.lookTop = {};
      for (const k of kinds) {
        const rows = got && listing.rows && Array.isArray(listing.rows[k]) ? listing.rows[k] : [];
        // A capture of yours that landed while this listing was out (listFresh) is newer than all of it, unless the
        // listing knows the run: its rows or its history then say which version's it is.
        const hist = got && listing.history && Array.isArray(listing.history[k]) ? listing.history[k] : [];
        const known = new Set(rows.concat(hist).map((r) => r && r.run_id));
        const fresh = ((VIEW.STORED.freshRows || {})[k] || []).filter((f) => !known.has(f.run_id));
        VIEW.STORED.lookRows[k] = fresh.concat(rows.filter(stored));
        // The working state with nothing of its own keeps a tutorial recording visible, labelled as another
        // build's; a run of another state of yours never stands in for this one.
        if (!live.LOOKV && !VIEW.STORED.lookRows[k].length) {
          // the newest stored run of any state (the serve reads past refused tries)
          const top = got && listing.newest_any ? listing.newest_any[k] || null : null;
          if (top && top.seeded)
            VIEW.STORED.lookRows[k] = [Object.assign({}, top, {
              state_match: vidsOf(top).includes(look) || seededHere(top, look) ? "probable" : "other_build" })];
        }
        VIEW.STORED.lookTop[k] = VIEW.STORED.lookRows[k][0] || null;
        const un = got && listing.unmatched ? listing.unmatched[k] : null;
        VIEW.STORED.lookUnmatched += typeof un === "number" ? un : 0;
      }
      // the working state's pickers list every state's stored runs too (a look lists only its own), each run known
      // by the version it measured
      if (got && listing.history && typeof listing.history === "object") VIEW.STORED.history = listing.history;
      for (const r of Object.values(VIEW.STORED.lookRows).concat(Object.values(VIEW.STORED.history || {})).flat())
        if (r && r.run_id && !r.seeded && (r.measured_version_id || r.version_id))   // a recording's label names its build
          RUN_VERSIONS.set(r.run_id, r.measured_version_id || r.version_id);
    }
    // the newest run, with the buffer table stored with it (serve runs {kinds} attaches `table`), so its
    // card draws once, table and all
    VIEW.STORED.run = row(0);
    // whether any state of this function has a stored result, so an empty working state points at History only then
    VIEW.STORED.elsewhere = got && !!listing.newest_any && kinds.some((k) => stored(listing.newest_any[k]));
    // the run timing has its own reader: sassedit.js
    VIEW.STORED.has = { ktime: !!row(1), sasstrace: !!row(2), profile: !!row(3) };
    if (arrival) live.reconcileHeld(arrival.held, { ktime: row(1), sasstrace: row(2), profile: row(3) });
    rec.arrival = null;
    arrival = null;
    const asks = [];
    for (const [kind, op] of [["ktime", "ktime_get"], ["sasstrace", "sass_trace_get"]]) {
      const ticket = kind === "ktime" ? ktimeRunsTicket() : null;
      const listCapture = kind === "sasstrace" ? beginRead("sasstraceList", { result: "sasstrace" }) : null;
      // a state with no run of its own still lists other versions' runs, and still opens none of them
      const listed = VIEW.STORED.has[kind] || (!live.LOOKV && !!((VIEW.STORED.history || {})[kind] || []).length);
      if (listed) asks.push(post(op, { name, function: fn, list_only: true }, capture).then((r) => {
        if (!captureCurrent(capture) || !captureCurrent(listCapture) || !(r && r.ok)) return;
        finishRead(listCapture);
        // with no state to filter by, a saved state's measure-only capture is never this copy's
        const runs = lookFilter(kind, ofFunction(r.runs || [], fn))
          .filter((x) => STATEV() || !x || x.measured_from !== "look");
        VIEW.STORED[kind] = newestRun(runs, fn);
        const m = VIEW.STORED[kind] && VIEW.STORED.lookRows && (VIEW.STORED.lookRows[kind] || [])
          .find((x) => x && x.run_id === VIEW.STORED[kind].run_id);
        if (m && m.state_match) VIEW.STORED[kind] = Object.assign({}, VIEW.STORED[kind], { state_match: m.state_match });
        if (!VIEW.STORED[kind]) VIEW.STORED.has[kind] = false;
        const SE = window.SassEdit;
        if (kind === "ktime") setKtimeRuns(runs, { name, ticket, onLoad: (id) => SE && SE.loadKtime && SE.loadKtime(id) });
        else
          setSassTraceRuns(runs, { name, capture: listCapture, onLoad: (id, o) => SE && SE.loadSassTrace && SE.loadSassTrace(id, o) });
      }));
    }
    await Promise.all(asks);
    if (!captureCurrent(capture)) return;
    finishRead(capture);
    VIEW.STORED.landed = true;
    VIEW.STORED.prev = null;
    storedLanded();
    // the profile is small: read now, so the NCU card and the SASS ncu column are there on arrival
    if (VIEW.STORED.has.profile && wantsStored("profile", name, fn) && window.SassEdit && SassEdit.loadStoredProfile)
      try { await SassEdit.loadStoredProfile(); } catch (e) {}
    // the tab on screen reads its own now (the SASS trace tab: sasstraceAutoLoad)
    if (VIEW.TAB === "ktime") loadStoredFor(VIEW.TAB);
  }
  function loadStoredFor(tab) {
    const SE = window.SassEdit;
    if (!SE || !SE.subject) return;
    const fn = $("func") ? $("func").value : "";
    const name = SE.subject().name;
    if (tab === "ktime" && wantsStored("ktime", name, fn) && VIEW.STORED.ktime && SE.loadKtime) {
      if (VIEW.KTLOADING && VIEW.KTLOADING.key === VIEW.STORED.key) return;     // already reading it
      const tok = VIEW.KTLOADING = Object.assign({}, VIEW.STORED.ktime, { key: VIEW.STORED.key, startedAt: performance.now() });
      paintKtime();
      Promise.resolve(SE.loadKtime(tok.run_id, { auto: true })).catch(() => null)
        .then(() => { if (VIEW.KTLOADING === tok) { VIEW.KTLOADING = null; paintKtime(); } });
    }
  }
  // A serve that runs nothing (--no-allow-run) refuses every capture, and any serve refuses one of an imported kernel
  // with no launch of this build to replay, the plan_only ask included (a 403 and a 409), so neither has a size.
  function nothingToSize() {
    const st = window.PanesBase && PanesBase.statusSync ? PanesBase.statusSync() : null;
    const g = window.LaunchPanel && LaunchPanel.gateState ? LaunchPanel.gateState() : null;
    return !!(st && st.allow_run === false) || !!(g && g.imported && g.importNeed);
  }
  // A trace tab's size chip: what the next capture records, asked with plan_only on the very body a press sends, so it
  // sizes what a press captures. The popover says it in words. A change asks again after a pause and only for the tab
  // on screen; a reply for an older body is dropped, and a failure is never kept.
  function sizeChip(c) {
    const S = { key: null, seq: 0, reply: null, pop: null, timer: 0, asking: false };
    // What a press would send now, and the key of what its answer reads, or null when no press could send it. The
    // answer reads the built source and its flags, and the saved plan's launch (a body may leave it to the plan), so a
    // rebuild or a saved plan asks again with the same body, even one whose cubin did not change.
    function current() {
      let body = null;
      try { body = c.body(); } catch (e) { body = null; }    // a setting a press would refuse: its box is marked
      if (!body) return null;
      body.plan_only = true;
      const art = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
      const d = (art && art.data) || {};
      const plan = window.LaunchPanel && LaunchPanel.plan ? LaunchPanel.plan() : null;
      return { body, key: JSON.stringify([body, d.orig_source || "", d.nvcc_flags || null, d.cubin_sha256 || "",
                                          plan || null, c.extra ? c.extra() : null]) };
    }
    function paint() {
      const btn = $(c.btn), pop = $(c.pop), slot = $(c.slot);
      if (!btn || !pop || !slot) return;
      // a cpu-only server captures nothing, so there is nothing to size (and no capture route to ask), nor does a
      // visitor's preview, whose door holds no plan of a capture, nor a capture the serve refuses (nothingToSize)
      slot.hidden = cpuNow() || Panes.preview() || nothingToSize() || !c.shown();
      // a hidden chip asks nothing: the ask the last kernel scheduled goes too
      if (slot.hidden) { clearTimeout(S.timer); if (S.pop) S.pop.close(); return; }
      if (!S.pop && window.KChrome && KChrome.pop) {
        S.pop = KChrome.pop(btn, pop, { align: "end", onOpen: () => { pop.innerHTML = c.html(S.reply); } });
        // a button in the words opens the pane's options that change them
        pop.addEventListener("click", (e) => {
          const b = e.target.closest && e.target.closest("[data-open-options]");
          if (b && window.OutputPane && OutputPane.openOptions) { S.pop.close(); OutputPane.openOptions(b.dataset.openOptions); }
        });
      }
      // the size on the chip is never the next capture's once a setting changed, so it goes at once (the slot
      // keeps its room) and the new size draws once; a setting changed back shows the size it had
      const now = current();
      if (!now || now.key !== S.key) {
        btn.style.visibility = "hidden";
        if (S.pop) S.pop.close();
      } else if (!S.asking) show(S.reply);
      clearTimeout(S.timer);
      // a server plan per change costs a split: only for the tab on screen (selectTab asks again on arrival)
      if (VIEW.TAB === c.tab) S.timer = setTimeout(ask, 250);
    }
    async function ask() {
      const now = current();
      if (!$(c.btn) || !now) {
        // nothing to size: a reply still on its way is for a body no press sends, and the next good body asks anew
        S.key = null; S.seq++;
        show(null);
        return;
      }
      if (now.key === S.key) return;
      S.key = now.key;
      const seq = ++S.seq;
      S.asking = true;
      let reply = null;
      try {
        const r = await fetch(c.url, { method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify(now.body) });
        reply = await r.json();
      } catch (e) { reply = null; }
      if (seq !== S.seq) return;
      // a setting, the build or the patch changed while this was out: its answer sizes a request no press sends
      // now, so it is dropped and asked anew, even when nothing repaints
      const after = current();
      if (!after || after.key !== S.key) { S.key = null; S.asking = false; paint(); return; }
      if (!reply || !reply.ok) S.key = null;              // a failure is never kept: the next paint asks again
      show(reply);
    }
    function show(reply) {
      const btn = $(c.btn);
      if (!btn) return;
      S.reply = reply;
      S.asking = false;
      const s = c.summary(reply);
      // the chip keeps its place while a refusal has no size: the press beside it says why
      btn.style.visibility = s ? "" : "hidden";
      if (s) { btn.textContent = s.text; btn.title = s.title; }
      const pop = $(c.pop);
      if (pop && S.pop && S.pop.isOpen()) pop.innerHTML = c.html(S.reply);
    }
    return paint;
  }
  const sizeOf = (reply) => {
    const ks = (reply && reply.ok && Array.isArray(reply.kernels) ? reply.kernels : []).filter((k) => k && k.estimate);
    if (!ks.length) return null;
    const sum = (f) => ks.reduce((n, k) => n + f(k.estimate), 0);
    return { kernels: ks, records: sum((e) => e.records * e.sides), bytes: sum((e) => e.bytes * e.sides),
             // the blocks only: what the CUDA operations would have added, in the same totals
             saved: sum((e) => (e.with_ops ? (e.with_ops.bytes - e.bytes) * e.sides : 0)),
             only: ks.some((k) => k.estimate.with_ops) };
  };
  const paintTraceSize = sizeChip({
    btn: "opTraceSize", pop: "opTraceSizePop", slot: "opTraceSizeSlot", tab: "waveform", url: "api/trace",
    shown: () => { const w = $("edItersWrap"); return !!w && !w.hidden; },
    body: () => {
      const bag = window.LaunchPanel && LaunchPanel.paramsOf ? LaunchPanel.paramsOf("trace") : null;
      const body = bag && window.LiveEdit && LiveEdit.traceBody ? LiveEdit.traceBody(bag) : null;
      return body && body.scope === "block" ? body : null;
    },
    summary: (reply) => {
      const s = sizeOf(reply);
      return s && { text: `${s.only ? "blocks only: " : ""}${s.records.toLocaleString()} records · ${fmtBytes(s.bytes)}` +
                          (s.saved > 0 ? `, ${fmtBytes(s.saved)} less` : ""),
        title: s.kernels.some((k) => k.estimate.sides > 1)
          ? "What the next CUDA trace reads back from both builds (SASS and else)" : "What the next CUDA trace reads back" };
    },
    html: (reply) => traceSizeHtml(reply),
  });
  // The SASS trace tab's: the warps, the records each keeps, what comes back and how much longer the traced copy is.
  const sassCost = (reply) => (reply && reply.ok && reply.plan && reply.plan.cost) || null;
  const paintSassTraceSize = sizeChip({
    btn: "stSize", pop: "stSizePop", slot: "stSizeSlot", tab: "sasstrace", url: "api/sass_trace",
    shown: () => !!(window.SassEdit && SassEdit.sassTracePressBody),
    body: () => SassEdit.sassTracePressBody(),
    // the capture on screen, whose counts the summary compares with: another capture asks again
    extra: () => { const d = shownSassTrace(); return d ? [d.recording_key || "", (d.traces || []).map((t) => t.total)] : null; },
    summary: (reply) => {
      const c = sassCost(reply);
      // the records it keeps, the count the meta line and the records view use, not the bytes allocated for them, and
      // how many times over that holds every row (the ring's "N passes"). The traced copy's length (static_slowdown)
      // is in the details only, because beside the records it read as their count.
      const passes = c && /^(\d+) passes$/.exec((reply.plan.ring && reply.plan.ring.why) || "");
      const of = c && keptOfShown(reply, c);
      const warps = c && `${c.warps} warp${c.warps === 1 ? "" : "s"} · `;
      // what the next capture keeps of what the program writes, when the capture on screen recorded the same
      // rows in the same warps (a loop's chip once said "up to 8,184 records" of the 64,896 it wrote)
      if (of) return { text: `${warps}next keeps ${of.kept.toLocaleString()} of ${of.written.toLocaleString()} records`,
                       title: `${of.written.toLocaleString()} is what the capture on screen wrote; its Keep all ` +
                              `offer captures every one. Click for the details` };
      return c && { text: `${warps}up to ${(c.warps * c.records_kept_per_warp).toLocaleString()} records` +
                          (passes ? `, room for every row ${passes[1]} times` : ""),
                    title: "What the next SASS trace records; click for the details" };
    },
    html: (reply) => sassTraceSizeHtml(reply),
  });
  function shownSassTrace() { const st = VIEW.ST && VIEW.ST.state ? VIEW.ST.state() : null; return (st && st.DOC) || null; }
  // The records the next capture keeps of those the capture on screen wrote, warp by warp, when that capture had
  // the plan's recording_key (the same build, launch, inputs, recorded rows and warps); else null.
  function keptOfShown(reply, c) {
    const d = shownSassTrace();
    if (!d || !d.recording_key || d.recording_key !== reply.recording_key || !Array.isArray(d.traces)) return null;
    let kept = 0, written = 0;
    for (const t of d.traces) {
      const n = Math.max(0, +t.total || 0);
      written += n; kept += Math.min(n, c.records_kept_per_warp);
    }
    return written > 0 ? { kept, written } : null;
  }
  function sassTraceSizeHtml(reply) {
    const c = sassCost(reply);
    if (!c) return "";
    const n = (v) => Number(v).toLocaleString(), rows = c.rows || {};
    const reads = reply.plan.reads && reply.plan.reads.mode;
    const readWords = reads === "all" ? "every register each row reads, and what it writes"
      : reads === "none" ? "what each row writes" : "what each row writes, and each load's and store's address";
    const rowWords = rows.recorded != null && rows.original != null && rows.recorded < rows.original
      ? `${n(rows.recorded)} of the ${n(rows.original)} rows` : `every row (${n(rows.original || 0)})`;
    return `<div class="op-sizehead">The next SASS trace records</div><ul>` +
      `<li>${esc(readWords)}, on ${esc(rowWords)}, in ${n(c.warps)} warp${c.warps === 1 ? "" : "s"}</li>` +
      `<li>${c.keep === "newest" ? "the newest" : "up to the first"} ${n(c.records_kept_per_warp)} records per warp ` +
      `(${esc(fmtBytes(c.bytes_per_record))} each); ${c.keep === "newest" ? "older" : "later"} ones are counted, ` +
      `not kept</li>` +
      // why that many, in the engine's own sentence (sasstrace driver ring note), as a bullet
      (reply.plan.ring && reply.plan.ring.note
        ? `<li>${esc(reply.plan.ring.note.replace(/^./, (x) => x.toLowerCase()).replace(/\.$/, ""))}</li>` : "") +
      `<li>${esc(fmtBytes(c.buffer_bytes))} comes back: the records with their headers, a spare ring and ` +
      `alignment room</li>` +
      `<li>the traced copy runs about ${c.static_slowdown < 10 ? Number(c.static_slowdown).toFixed(1) : Math.round(c.static_slowdown)} ` +
      `instructions for each one of the original's, ` +
      `so it runs slower: read it for values, not timing</li></ul>` +
      /* not a wait: the label of a button that opens the pane's Advanced options. */
      '<p><button type="button" class="se-btn" data-open-options="sasstrace">Change what it records…</button></p>';
  }
  function traceSizeHtml(reply) {
    const s = sizeOf(reply);
    if (!s) return "";
    const n = (v) => Number(v).toLocaleString();
    const rows = s.kernels.map((k) => {
      const e = k.estimate;
      const what = [e.ops ? `${n(e.ops)} CUDA operation${e.ops === 1 ? "" : "s"}` : "",
        e.block_points ? `${n(e.block_points)} block value${e.block_points === 1 ? "" : "s"}` : ""].filter(Boolean).join(" and ");
      const keep = e.iters > 1 ? `the first ${e.iters} firings` : "the last firing";
      const sides = e.sides > 1 ? `from each of the 2 builds (SASS and else)` : "from the SASS build";
      // the blocks only: what the CUDA operations would have added (blocktrace estimate with_ops)
      const w = e.with_ops, saved = w && w.records > e.records
        ? `<li>skipping the ${n(w.ops)} CUDA operation${w.ops === 1 ? "" : "s"} saves ` +
          `${n((w.records - e.records) * e.sides)} records and ${esc(fmtBytes((w.bytes - e.bytes) * e.sides))}</li>` : "";
      return `<li><b>${esc(k.kernel || "")}</b>: ${what}, in ${n(e.threads)} thread${e.threads === 1 ? "" : "s"}, ` +
        `keeping ${keep} of each: at most ${n(e.records)} records, ${esc(fmtBytes(e.bytes))} ${sides}</li>` + saved +
        (k.warnings || []).map((w) => `<li class="op-sizewarn">${esc(w)}</li>`).join("");
    }).join("");
    return `<div class="op-sizehead">The next CUDA trace records</div><ul>${rows}</ul>` +
      `<p>Each value is one store in the traced kernel, so it runs slower than the real one: read it for values, ` +
      `not timing.</p>`;
  }

  // Runs of the function on screen only: another kernel's capture offered here switched the subject.
  const ofFunction = (runs, fn) => (Array.isArray(runs) && fn
    ? runs.filter((r) => !r || !r.function || r.function === fn) : runs);

  window.OutputPaneTraces = { bind, storedTimingLive, storedTimingRun, newestRun, setTimingLoading, paintStoredTiming,
      wireSassTraceRowHover, sasstraceLight, sasstraceSource, sasstraceSubexpr, sasstraceFollowListing, wireSassTraceRuns, setSassTraceRuns,
      sasstraceAutoLoad,
      sasstraceEmptyHtml, sasstraceOf, sasstraceVerdictLine, paintSassTrace, traceOtherChip, showTrace,
      wireTraceRow, paintTraceResult, prepareTraceResult, provChip, storedOneLabel, provWords, plainWords, storedStop,
      storedRunWords, storedVerdictLine, storedOtherWhy, storedOtherVid, storedSummary, paintStoredVerdict, storedRunLanded, storedLanded,
      wantsStored, arriveStored, loadStoredFor, ofFunction, paintTraceSize, traceSizeHtml, paintSassTraceSize,
      sassTraceSizeHtml };
})();
