"use strict";
// window.KLookMeasure: measure this state (docs/ux/HISTORY_STATE_CONTRACTS.md decision g). In look mode the state bar's
// menu runs, times, traces or profiles the looked state's own frozen build: the request names version_id, so the serve dispatches
// its frozen cubin (serve/look_measure.py) and writes nothing of the working copy; app.js's look write-net lets exactly
// these through. Each row shows the verb's cost (LaunchPanel.VERBS tip) and the GPU's price before dispatch. The result
// belongs to the state (measured_from: "look"), paints into the look's own result slots, and wears "measured from look".

(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  // Its shortest unique prefix (vname.js); the full id in titles.
  const shortId = (v) => (v ? (typeof KVName !== "undefined" ? KVName.short(v)
    : String(v).slice(0, 10)) : "");

  // The op, the launch verb whose cost note it shares, the result tab, and the words.
  const KINDS = [
    { kind: "run", op: "sassrun", verb: "run", tab: "overview", label: "Run",
      busy: "running" },
    { kind: "time", op: "sassrun", verb: "time", tab: "timing", label: "Perf",
      busy: "timing" },
    { kind: "ktime", op: "ktime", verb: "ktime", tab: "ktime", label: "Warp timeline",
      busy: "capturing its Warp timeline" },
    { kind: "trace", op: "trace", verb: "trace", tab: "waveform", label: "CUDA trace",
      busy: "tracing its CUDA values" },
    { kind: "sasstrace", op: "sass_trace", verb: "sass_trace", tab: "sasstrace", label: "SASS trace",
      busy: "tracing its SASS" },
    { kind: "profile", op: "profile", verb: "profile", tab: "profile", label: "NCU profile",
      busy: "profiling" },
  ];
  // The SASS trace pane's own choices (LaunchRules.paramsFor), which pick what is recorded, never what runs.
  const SASS_TRACE_KEYS = ["warps", "capture_mode", "fence", "ring_bytes", "lanes", "range", "ranges", "profile"];
  const byKind = (k) => KINDS.find((x) => x.kind === k) || null;

  // Beside version_id rides what picks the launch (the plan's), and for a profile the raw report when "Download files
  // when ready" will save it. A run is untimed whatever the plan's bench says, and reads back what the Execution
  // pane's Run would (LaunchPanel.paramsOf). The traces take the pane's own choices (`pane`): the warps, rows and
  // lanes a SASS trace records, and the warp a CUDA trace records. A CUDA trace asks as the Execution pane's does
  // (livearmed.js): the plan rides without `plan`, and `kernel` names the function.
  function body(kind, o) {
    const k = byKind(kind);
    if (!k || !o || !o.name || !o.vid) return null;
    const b = { name: o.name, plan: true, version_id: o.vid };
    if (o.fn) b.function = o.fn;
    if (kind === "run") {
      b.bench = false;
      if (o.readback) Object.assign(b, o.readback);
    }
    if (kind === "sasstrace" && o.pane)
      for (const key of SASS_TRACE_KEYS) if (o.pane[key] !== undefined) b[key] = o.pane[key];
    if (kind === "trace") {
      delete b.plan;
      if (b.function) { b.kernel = b.function; delete b.function; }
      if (o.pane && typeof o.pane.warp === "number") b.warp = o.pane.warp;
    }
    if (kind === "time") {
      b.bench = o.bench || true;
      // the Timing tab's phased-timing choice, beside bench (LaunchRules.paramsFor)
      if (o.phasedTiming !== undefined) b.phased_timing = o.phasedTiming;
    }
    // only that option asks: "next profile keeps .ncu-rep" never reached a look's profile (dlready.js)
    if (kind === "profile" && window.DlReady && DlReady.on()) b.report = true;
    return { op: k.op, body: b };
  }

  // The verb's own help tip, then where it runs and what that GPU costs.
  function costNote(tip, gpu, info) {
    const where = gpu ? "on " + gpu + (info ? " (" + info + ")" : "")
      : "on the server's default GPU";
    return [tip || "", "a GPU dispatch " + where].filter(Boolean).join(" · ");
  }

  // rows: [{kind, label, note, why}]. A reason every row shares (no GPU on this serve) is said once, under the head,
  // and the rows are dimmed, rather than the same long sentence on each of them.
  function menuHtml(vid, rows) {
    const shared = rows.length > 1 && rows[0].why && rows.every((r) => r.why === rows[0].why) ? rows[0].why : "";
    return `<div class="lm-head">Measure <b data-vid="${esc(vid)}">${esc(shortId(vid))}</b> as it is: its own frozen ` +
      `build. Your working copy, its drafts and your steps stay as they are.</div>` +
      (shared ? `<div class="lm-shared">Needs ${esc(shared)}</div>` : "") +
      rows.map((r) => `<button type="button" role="menuitem" class="lm-item" data-lm="${esc(r.kind)}"` +
        `${r.why ? " disabled" : ""} title="${esc(r.why ? "Needs " + r.why : r.note)}">` +
        `<span class="lm-label">${esc(r.label)}</span>` +
        (shared ? "" : `<span class="lm-cost">${esc(r.why ? "needs " + r.why : r.note)}</span>`) +
        `</button>`).join("") +
      `<div class="lm-foot">Stored as this state's run, not your working copy's.</div>`;
  }

  // serve/patches.py _no_verdict_refusal: no check vouches for the looked state's bytes, and its inline SASS edit
  // re-applies with a checkout of that state, Work from here (`reapply: "inline_sass"`). Offered only for the state
  // on screen: `here` is {name, vid}, the loaded kernel and the looked state. -> the toast's action words, or null.
  const REAPPLY_NOTE = "if the re-apply makes different bytes, this version stays refused and the re-apply is a " +
    "new version";
  function reapplyOffer(r, here) {
    if (!r || r.code !== "no_verdict" || r.reapply !== "inline_sass" || !here) return null;
    if (!r.version_id || r.version_id !== here.vid || !r.name || r.name !== here.name) return null;
    return { label: "Re-apply and verify", note: REAPPLY_NOTE,
             title: "Work from " + r.version_id + ": apply its inline SASS edit again and check the bytes; " +
                    REAPPLY_NOTE };
  }

  if (typeof module === "object" && module.exports)
    module.exports = { KINDS, body, costNote, menuHtml, reapplyOffer };
  if (typeof document === "undefined" || typeof window === "undefined") return;

  let MENU = null;       // the open menu element
  let ANCHOR = null;     // what opened it
  let BUSY = null;       // {kind, vid} while a measure runs

  const looking = () => (window.KSubject && KSubject.looking ? KSubject.looking() : null);
  const current = () => (window.KSubject && KSubject.current ? KSubject.current() : null);
  // What the state bar's Work from here would act on now (app.js LOOK), or null while the bar offers none
  // (statebar.js model workWhy: a twin's state, a project target's SASS state, several files, no serve).
  function workHere() {
    const L = window.AppLive && AppLive.look ? AppLive.look() : null;
    const why = window.KStateBar && KStateBar.workWhy ? KStateBar.workWhy(L && L.vid) : "no state bar";
    return L && L.vid && L.file && !why ? { name: String(L.file).replace(/\.json$/, ""), vid: L.vid } : null;
  }
  function funcNow() {
    const c = current();
    const sel = document.getElementById("func");
    return (sel && sel.value) || (c && c.func) || null;
  }
  const repaintBar = () => { if (window.KStateBar && KStateBar.repaint) KStateBar.repaint(); };
  const toast = (t, o) => { if (window.KStateBar && KStateBar.toast) KStateBar.toast(t, o); };

  /** Why `kind` cannot be measured now, in words ("" when it can). */
  function refusal(kind) {
    if (!looking()) return "a look: Measure this state measures the state on screen";
    if (BUSY) return "the measure in flight to finish (" + byKind(BUSY.kind).busy + ")";
    if (!funcNow()) return "a kernel picked in the viewer";
    const LP = window.LaunchPanel;
    const gpu = LP && LP.gpuRefusal ? LP.gpuRefusal() : "";
    if (gpu) return gpu;
    const B = window.Boundary;
    if (kind === "profile" && B && B.profileUnavailable) {
      const why = B.profileUnavailable();
      if (why) return typeof why === "string" ? why : "Nsight Compute on the GPU server";
    }
    return "";
  }
  function rowsNow() {
    const LP = window.LaunchPanel, B = window.Boundary;
    const gt = B && B.defaultGpuType ? B.defaultGpuType() : null;
    const info = gt && B && B.gpuInfo ? B.gpuInfo(gt) : "";
    return KINDS.map((k) => ({
      kind: k.kind, label: k.label, why: refusal(k.kind),
      note: costNote(LP && LP.VERBS && LP.VERBS[k.verb] ? LP.VERBS[k.verb].tip : "",
                     gt && B.gpuName ? B.gpuName(gt) : gt, info) }));
  }

  function close() {
    if (MENU) { MENU.remove(); MENU = null; }
    document.querySelectorAll("[data-sb=measure][aria-expanded=true]")
      .forEach((b) => b.setAttribute("aria-expanded", "false"));
  }
  // The menu hangs on the body and goes when it closes, so a close by key gives the keyboard back to what opened it.
  function handBack() {
    const a = ANCHOR && ANCHOR.isConnected ? ANCHOR : document.querySelector("[data-sb=measure]");
    close();
    if (a) a.focus();
  }
  /** The menu under `anchor` (the bar's button, or a look-block button). */
  function open(anchor) {
    const vid = looking();
    close();
    if (!vid || !anchor) return;
    ANCHOR = anchor;
    MENU = document.createElement("div");
    MENU.id = "sbMeasure";
    MENU.className = "lm-menu";
    MENU.setAttribute("role", "menu");
    MENU.setAttribute("aria-label", "Measure this state");
    MENU.innerHTML = menuHtml(vid, rowsNow());
    document.body.appendChild(MENU);
    const r = anchor.getBoundingClientRect();
    const w = MENU.offsetWidth, h = MENU.offsetHeight;
    MENU.style.left = Math.max(8, Math.min(r.left, window.innerWidth - w - 8)) + "px";
    MENU.style.top = (r.bottom + 4 + h > window.innerHeight ? Math.max(8, r.top - h - 4)
      : r.bottom + 4) + "px";
    if (anchor.matches && anchor.matches("[data-sb=measure]")) anchor.setAttribute("aria-expanded", "true");
    const first = MENU.querySelector(".lm-item:not([disabled])");
    if (first) first.focus();
  }

  /** A pending reply (a run that outlived its wait): read until it is done. */
  async function settle(r) {
    for (let i = 0; r && r.pending && r.id && i < 450; i++) {
      await new Promise((res) => setTimeout(res, 2000));
      const t = await Panes.httpPost("api/run_result", { id: r.id });
      r = t && t.json ? t.json : r;
    }
    return r;
  }

  /** Dispatch one measure of the looked state. -> the reply, or null. */
  async function measure(kind) {
    close();
    const k = byKind(kind);
    if (!k) return null;
    const why = refusal(kind);
    if (why) { toast("Not measured: needs " + why, { kind: "warn" }); return null; }
    const vid = looking(), cur = current();
    const name = String(cur.file || "").replace(/\.json$/, ""), fn = funcNow();
    let bench = null, phasedTiming, readback = null, pane = null;
    if ((kind === "sasstrace" || kind === "trace") && window.LaunchPanel && LaunchPanel.paramsOf) {
      try { pane = LaunchPanel.paramsOf(k.verb); } catch (e) { pane = null; }
    }
    if (kind === "run" && window.LaunchPanel && LaunchPanel.paramsOf) {
      // the Execution pane's own run, untimed: its read-back choices, as its Run would send them
      try {
        const lp = LaunchPanel.paramsOf("run", { timed: false });
        readback = { readback_elements: lp.readback_elements, readback_storage: lp.readback_storage };
      } catch (e) { readback = null; }
    }
    if (kind === "time" && window.LaunchPanel && LaunchPanel.paramsFor) {
      // The plan's bench block, else the default, and the phased-timing choice.
      try {
        const lp = LaunchPanel.paramsFor("run", { timed: true, plan: LaunchPanel.plan ? LaunchPanel.plan() : null });
        bench = lp.bench || null;
        phasedTiming = lp.phased_timing;
      } catch (e) { bench = null; }
    }
    const req = body(kind, { name, fn, vid, bench, phasedTiming, readback, pane });
    BUSY = { kind, vid, startedAt: performance.now() };
    repaintBar();
    const OP = window.OutputPane;
    const clock = window.BuildProfile?.dispatch({verb: kind, trigger: "measure frozen state"});
    const capture = OP?.beginCapture(k.op === "sassrun" ? "run" : kind, { look: true });
    const spin = OP && OP.showBusy ? OP.showBusy(esc("measuring " + shortId(vid) + " (its own build) · " +
                                                     k.busy) + "&hellip;", { op: "measure", clock }) : null;
    let r = null;
    try {
      const t = await Panes.httpPost("api/" + req.op, req.body);
      r = await settle(t && t.json ? t.json : { ok: false, error: "HTTP " + (t && t.status) });
    } catch (e) {
      r = { ok: false, error: String((e && e.message) || e) };
    } finally {
      BUSY = null;
      repaintBar();
    }
    const here = OP?.captureCurrent(capture);
    if (!r || r.ok !== true) {
      clock?.abandon(r?.error || r?.stage || "measure failed");
      if (spin != null && OP && OP.clearBusy) OP.clearBusy("", spin);
      const why = "Not measured: " + ((r && (r.error || r.stage)) || "the server did not answer");
      // judged by the screen now, not by the request: the person may have moved while it was out, and again before
      // the click
      const offer = reapplyOffer(r, workHere());
      const run = () => {
        if (reapplyOffer(r, workHere())) AppLive.workFromHere();
        else toast("Nothing re-applied: the page no longer shows " + shortId(r.version_id) + " where Work from " +
                   "here can bring it back, so look at it again", { kind: "warn" });
      };
      toast(offer ? why + " · " + offer.note : why, offer
        ? { kind: "bad", action: { label: offer.label, title: offer.title, run } } : { kind: "bad", ms: 12000 });
      return r;
    }
    clock?.painted();
    if (here && OP) {
      const ctx = { fn, name, capture, clock: clock?.id };
      if (k.op === "sassrun") OP.showRun(r, ctx);
      else if (kind === "ktime" && OP.showKtime)
        OP.showKtime(r, Object.assign({ top: 0, run_id: r.run_id }, ctx));
      else if (kind === "sasstrace" && OP.showSassTrace)
        OP.showSassTrace(r, Object.assign({ top: 0, run_id: r.run_id }, ctx));
      else if (kind === "trace" && OP.showTraceResult) {
        // the waveform lands when the trace catalog is read again (OutputPane.traceReady), as the
        // Execution pane's trace does; the looked state's row is the one on screen (app_traces.js)
        OP.showTraceResult(r, ctx);
        if (OP.traceReady) await OP.traceReady(capture);
      }
      else if (kind === "profile" && OP.showProfile) OP.showProfile(r, Object.assign({ top: 0 }, ctx));
      if (OP.selectTab) OP.selectTab(k.tab);
      if (OP.refreshStored) OP.refreshStored();
    } else if (spin != null && OP && OP.clearBusy) OP.clearBusy("", spin);
    toast("Measured " + shortId(vid) + " · " + k.label + ": stored as its run (measured from look). " +
          "Your working copy is unchanged.", { ms: 9000 });
    return r;
  }

  document.addEventListener("click", (e) => {
    const t = e.target;
    const item = t && t.closest ? t.closest("#sbMeasure .lm-item") : null;
    if (item) { if (!item.disabled) { handBack(); measure(item.dataset.lm); } return; }
    if (MENU && !(t && t.closest && (t.closest("#sbMeasure") || t.closest("[data-sb=measure]") ||
                                     t.closest("[data-measure]")))) close();
    // The look block's "Measure <state>" (outputpane.js) opens the same menu.
    const ov = t && t.closest ? t.closest("[data-measure]") : null;
    if (ov && !ov.disabled) { if (MENU) close(); else open(ov); }
  });
  document.addEventListener("keydown", (e) => {
    if (!MENU) return;
    if (e.key === "Escape") { e.preventDefault(); e.stopImmediatePropagation(); handBack(); return; }
    if (e.key === "Tab") { handBack(); return; }        // the Tab goes on from the button
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      const items = [...MENU.querySelectorAll(".lm-item:not([disabled])")];
      const i = items.indexOf(document.activeElement);
      const n = items[(i + (e.key === "ArrowDown" ? 1 : items.length - 1)) % Math.max(1, items.length)];
      if (n) { e.preventDefault(); n.focus(); }
    }
  }, true);
  document.addEventListener("kscope:subject", () => close());

  window.KLookMeasure = { open, close, measure, busy: () => BUSY, refusal,
                          KINDS, body, costNote, menuHtml, reapplyOffer };
})();
