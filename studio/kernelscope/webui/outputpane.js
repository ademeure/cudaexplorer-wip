"use strict";
// The Execution pane, id `output` (docs/OUTPUT_PANE.md): results as tabs under a one-line verdict. outputpane_*.js
// hold the renderers and tab halves; this file owns the result slots, the tabs and the verdict line.

(function () {
  const { resultVid, fmtNum, fmtVal, fmtUs, fmtStageMs, fmtBytes, short, stdoutHtml, stdoutPairHtml,
      recordTiming, timingHistory, sideNames, provenanceHtml,
      looksLikeFault, sanitizeOfferHtml, sanitizerHtml, detailsHtml, wireRaw, chip, loopTruncatedBadge,
      planChips, withDefaultLaunchBadge, defaultLaunchHtml, clockChip, serverMsOf, serverTimesHtml,
      e2eBarHtml, closeClock, refreshE2eBars, failWord, runFailWord, verdictLine, traceVerdictLine, traceSummaryLine,
      traceDetailsHtml, overviewHtml, pickTab } = window.OutputPaneRender;
  const { confirmH5Store, markH5Gone, wireH5Fixes, paintH5Save, openH5Save, keepH5SaveAnchored, runNumscope, insassCompileMs, insassPatchMs, insassLedgerHtml,
      scheduleBadge, insassUnverifiedHtml, insassUnverifiedBadge, inlineSassHtml, inlineSassStatus,
      inlineSassVerdict, inlineSassCardHtml, ledgerCardHtml, keptCardsHtml, clearInlineSass, paintInlineSass,
      wireExplainedRefusal, insassAggrLabel, insassAggressive, insassAggrChip,
      insassAggrRowsHtml, syncModeDiffLines } = window.OutputPaneInsass;
  const { profileLive, profBody, profileUnavailable, paintProfileTop, paintProfileEmpty,
      onProfileSubject,
      fmtDurNs, fmtPctTile, ncuCardHtml, noteStaleProfile, paintProfile, wireNcuVs, pairTabBadge,
      onProfilePair, ktVsHost, paintKtimeVs, pairBadgeHtml, timingPair, waveVsHost, paintWaveVs, onPair,
      syncAutoDl, paintProfileRuns, wireProfileRuns, markProfileOther } = window.OutputPaneProfile;
  const { ktimeOf, ktimeLive, ktimeWithheldOf, ktimeWithheld, ktMB, ktimeWithheldCount, ktimeWithheldCard,
      ktimeScheduleChip, ktimeNoLead, ktimeLead, ktimeVerdictLine, sassInsns,
      captureFitsListing, ktimeMatchesSass, ktimeStaleWhy, sassRendered, sassRowIndexOfPc, lightRowSource, ktimeWaitsByPc,
      ktimeStat, setKtimeStat,
      measuredAtText, measuredAtDoubt, setKtimeRuns, ktimeRunsTicket, keepFocusIn, ktimeShortHead, pcRefsAsRows,
      paintKtimeRuns, runPickerHtml,
      shardPatchRows, ktimeView, selectKtimeView, clearKtimePickError, ktimeViewSwitchHtml, paintKtimeViewSwitch,
      paintKtimeShards, wireKtimeShards, wireKtimeRuns, wireAllOptions, pinKtimePoint, ktimeRunWhen, runOptionWhen,
      paintKtime, paintKtimeGutter, wireKtimePick, ktimeRowsShown, ktimeGoto, wireKtimeFollow, ktimeRowHover, wireKtimeRowHover, paintKtimeResult } =
      window.OutputPaneKtime;
  // Every Warp timeline (A, the comparison's B and their activity graphs) holds under the page's pin through one hook
  // (docs/SOURCE_IDE.md "Jump"); the widget itself never reads Panes.
  if (window.Ktimeline && Ktimeline.setHeld)
    Ktimeline.setHeld(() => !!(window.Panes && Panes.pinActive && Panes.pinActive()));
  const { storedTimingLive, storedTimingRun, setTimingLoading, paintStoredTiming, wireSassTraceRowHover,
      sasstraceLight, wireSassTraceRuns, setSassTraceRuns, sasstraceAutoLoad, sasstraceEmptyHtml, sasstraceOf,
      sasstraceVerdictLine, paintSassTrace, traceOtherChip, showTrace, wireTraceRow, paintTraceResult, prepareTraceResult,
      provChip, storedOneLabel, provWords, plainWords, storedStop, storedRunWords, storedVerdictLine,
      storedOtherWhy, storedOtherVid, storedSummary, paintStoredVerdict, storedRunLanded, storedLanded, wantsStored,
      arriveStored, loadStoredFor, ofFunction, sasstraceSource, sasstraceSubexpr, sasstraceFollowListing, paintTraceSize,
      paintSassTraceSize } = window.OutputPaneTraces;
  const OB = window.OutputPaneBusy || {
    bind() {}, isBusy: () => false, busySeq: () => 0, setVerdictBusy() {},
    busyAway: () => null, setBusyAway() {}, busyKey: () => null, setBusyTimingPainted() {},
    showBusy: () => 0, clearBusy: () => false, busyToken: () => null, advanceBusy: () => false,
    paintError() {}, busyOp: () => "running",
  };
  const OV = window.OutputPaneViews || {
    bind() {}, tabEl: () => null, stdoutText: () => "", tabHas: () => false,
    lookPick: () => null, freshOn: () => false, lookTabMark: () => null, lookMissTip: () => "",
    staleChip: () => "", staleOf: () => "", setTimelineOnly() {}, paintTabs() {}, selectTab() {},
    hasProfileFor: () => false, openRunH5() {}, recordedShown: () => false, restingHtml: () => "",
    storedReading: () => false, paintResting() {}, setVerdict() {}, headUpLine: () => false,
    syncHeadUp() {}, holdVerdictCore() {}, runBuilt() {}, earlierChip: () => "",
    markProfileEarlier() {}, markStale() {}, reveal() {}, traceShown: () => null,
    traceSummary: () => null, verdictProvNow: () => null, ovFollowVerdict() {}, syncTabProv() {},
    observeTabProv() {}, paintOverview() {}, wireOverviewLinks() {}, post: async () => ({ ok: false }),
    comparisonKey: (op, body) => JSON.stringify([op, body]),
    comparisonOf: () => null, comparison: async () => ({ ok: false }), paintRun() {}, wireSanitize() {},
    guardFocus() {}, openOptions() {}, wireOptions() {}, busyTiming: () => false,
  };
  const { showBusy, clearBusy, busyToken, advanceBusy, paintError } = OB;
  const { tabEl, stdoutText, tabHas, lookPick, freshOn, lookTabMark, lookMissTip,
      staleChip, staleOf, setTimelineOnly, paintTabs, selectTab, hasProfileFor, openRunH5,
      recordedShown, restingHtml, storedReading, paintResting, setVerdict,
      syncHeadUp, runBuilt, earlierChip, markProfileEarlier, markStale,
      reveal, traceShown, traceSummary, verdictProvNow, ovFollowVerdict, syncTabProv,
      observeTabProv, paintOverview, post, comparisonKey, comparisonOf, comparison, paintRun,
      guardFocus, openOptions, wireOptions, busyTiming } = OV;
  const $ = (id) => document.getElementById(id);
  const esc = (window.Panes && Panes.esc) || ((s) => String(s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;"));
  // A plain function with a typeof guard, so node harnesses can lift it bare.
  function fnShort(fn) {
    const F = typeof window !== "undefined" && window.FnNames;
    return (F && fn) ? F.label(String(fn)) : (fn == null ? "" : String(fn));
  }

  // One source for both lists (uicaps.js), overwritten in place from /api/status `ui`.
  const { tabs: TABS, after_choices: AFTER_CHOICES } = UICaps.caps;
  const resultSlots = () => ({ run: null, runCtx: null, runKey: "", runVid: null, trace: null,
    traceCtx: null, traceRes: null, profile: null, profileKey: "", profileVid: null,
    profileCtx: null, profileStaleNoted: null, profileStaleWhy: null, traceStaleWhy: null, error: null,
    ktime: null, ktimeCtx: null, ktimeKey: "", ktimeStale: null, ktimeError: null, ktimeRun: null, sasstrace: null,
    storedTiming: null, stdoutSrc: "", inlineSass: null, compile: null, timingLoading: null, timingLoadingAt: null });
  function resultView() {
    return {
      TAB: "overview",
      WF: null,
      KT: null,
      ST: null,
      lastTraceObj: null,
      OV_VPROV: null,
      timingView: {},
      KTBASESASS: null,
      KTLOAD: null,
      kruns: {rows: [], selected: null, fresh: null, clock: 0, landed: 0,
        failed: null, failedAt: 0, name: null, failedName: null, takenAt: 0},
      KTOPENING: null,
      KTOPENING_N: 0,
      KTHOVERQ: null,
      KTHOVERT: null,
      KTFOLLOW: null,
      KTROWLIT: null,
      KTROWPROD: false,
      KTROWSELECTED: null,
      STRUNS: [],
      STRUNID: null,
      STLOAD: null,
      STRUNS_FRESH: false,
      STROWLIT: null,
      STRUNS_NAME: null,
      KTLOADING: null,
      AWAY: new Map(),          // a subject's result line while another subject is on screen (paintStoredVerdict)
      STORED: { key: "", has: null, ktime: null, sasstrace: null, run: null },
      comparisons: new Map(),
      VS: { mode: { ncu: "off", kt: "off", ...savedVsModes() },
      pin: { ncu: new Map(), kt: new Map() },
      ktB: null, ktShowB: false, ktBRun: null, ktBHeld: false },
      PAIR: { tm: { key: null }, badge: {}, last: null },
      PAIR_BADGE: Object.create(null),
    };
  }
  // the compare tabs' modes persist across pages (outputpane_profile.js). Both start off; the key moved
  // from kscope.vsPrevious when they did, because every choice saved both tabs' modes, so a saved "previous" was
  // most often the old default and not a choice. Every result view starts with them, a look's as the page's own
  //. In a look, the implicit B (the working copy, statepair.js) still decides the profile compare until it
  // is cleared, and it sets the Warp timeline's mode to "previous" (outputpane_profile.js onPair).
  const VS_KEY = "kscope.vsMode@2";
  function savedVsModes() {
    try {
      const saved = JSON.parse(localStorage.getItem(VS_KEY) || "null");
      if (saved && typeof saved === "object") return saved;
    } catch (e) {}
    return {};
  }
  const resultOwner = () => ({ id: Symbol("result view"), slots: resultSlots(),
    pending: new Map(), attempts: new Map(), reads: new Map(), revisions: new Map(),
    view: resultView(), dom: null, verdict: null, closed: false, latest: null });
  function cacheComparison(cache, key, value) {
    cache.delete(key);
    cache.set(key, value);
    if (cache.size > 32) cache.delete(cache.keys().next().value);
  }
  const workingResults = resultOwner();
  let selectedResults = workingResults;
  let CUR = selectedResults.slots;
  let VIEW = selectedResults.view;
  // The Timing tab lives in timingpane.js; a page that loads this file alone gets one that paints nothing.
  const TIMING = window.TimingPane || { bind() {}, SOL_KEYS: [], ACROSS_RUNS: 2, solMetrics: () => null,
    solHtml: () => "", solConfig: () => ({}), paintTiming() {}, timingHtml: () => "", timingControlsHtml: () => "",
    changeClass: () => "", prevClass: () => "", noiseOf: () => 2, prevOnThisGpu: () => null, prevNoise: () => 2,
    serverPrev: () => undefined, runTimed: () => true, storedShown: (c) => c.storedTiming || null };
  const bindTiming = () => TIMING.bind({ esc, fmtNum, fmtUs, sideNames, tabEl, CUR, timingHistory,
    timingView: VIEW.timingView, resultsHeld: () => resultsHeld(), paintTabs: () => paintTabs(),
    lookTag: (o) => lookTag(o), pairTiming: () => timingPair(),
    otherBuildChip: (o) => otherBuildChip(o), goToHtml: (o, el) => goToHtml(o, el), timingOther: (st) => timingOther(st) });
  bindTiming();
  const { solMetrics, solHtml, solConfig, paintTiming, timingHtml, timingControlsHtml } = TIMING;
  const subjKey = (name, fn) => String(name || "") + " \u00b7 " + String(fn || "");
  // the slot that holds the capture a verdict line reports
  const verdictSlot = (source) => ({ trace: "traceRes", profile: "profile", ktime: "ktime", sasstrace: "sasstrace",
                                      inlineSass: "inlineSass", inlineSassError: "inlineSass", error: "error" })[source] || "run";
  // Look mode (HISTORY_STATE_CONTRACTS.md §1.5, §2.6): working and frozen results own separate slots, never copied.
  let LOOKV = null;
  // The working state the tabs follow (kscope:working): a previous working copy's numbers never show unlabelled.
  let WORKV = null;
  let WORKFILE = null;
  const curFile = () => (window.KSubject && KSubject.current ? (KSubject.current() || {}).file : null);
  const resultDocument = () => window.LiveEdit?.workingDocumentIdentity?.() ?? curFile();
  // another kernel's working state never filters this one's runs
  const workNow = () => (WORKV && WORKFILE && WORKFILE === curFile() ? WORKV : null);
  const STATEV = () => LOOKV || workNow();
  let LOOKGEN = 0;             // every selection invalidates stored readers
  let resultSequence = 0;
  let tabChoice = 0;
  function freezeResult(value) {
    if (value && typeof value === "object" && !Object.isFrozen(value)) {
      Object.values(value).forEach(freezeResult);
      Object.freeze(value);
    }
    return value;
  }
  const ownerOf = (capture) => capture && (capture.owner === workingResults.id ? workingResults
    : capture.owner === selectedResults.id ? selectedResults : null);
  // The SASS trace line's "capture again" is offered only by the latest press's capture with nothing changed
  // since (paintSassTrace checks KEEPGEN): each press and each change bumps it, so a deferred result offers nothing.
  let KEEPGEN = 0;
  const dropKeepAll = () => { KEEPGEN++; try { workingResults.view.ST?.dropOffer(); } catch (e) {} };
  function beginCapture(kind, opts) {
    const owner = opts?.look ? selectedResults : workingResults;
    dropKeepAll();                         // another press: the last capture's offer to capture again goes
    const attempt = (owner.attempts.get(kind) || 0) + 1;
    owner.attempts.set(kind, attempt);
    owner.reads.forEach(read => {
      if (read.capture.kind === kind) { read.controller?.abort(); read.failed = true; read.pending = false; }
    });
    return Object.freeze({ kind, attempt, owner: owner.id, keep: KEEPGEN,
      clock: window.BuildProfile?.clockId?.() ?? null,
      afterRun: AFTER_CHOICES.includes(opts?.afterRun) ? opts.afterRun : RUN_AFTER || AFTER,
      identity: window.AppLive?.artifactIdentity?.(),
      artifact: owner === workingResults ? window.AppLive?.workingArtifactEpoch?.() : null });
  }
  // `ownBuild`: the caller vouches that the artifact on screen is the capture's own build (a run that rode it), so
  // that build's later view loads (the fast view, phase B) do not orphan it; a newer attempt still does.
  function adoptCapture(capture, ownBuild) {
    const owner = ownerOf(capture);
    if (owner !== workingResults || owner.closed || capture.attempt !== owner.attempts.get(capture.kind) ||
        (!ownBuild && capture.identity !== window.AppLive?.artifactIdentity?.())) return null;
    return Object.freeze({...capture, identity: window.AppLive?.artifactIdentity?.(),
                          artifact: window.AppLive?.workingArtifactEpoch?.()});
  }
  function beginRead(kind, opts = {}) {
    const owner = selectedResults, previous = owner.reads.get(kind);
    if (opts.once && previous?.key === opts.key && !previous.failed &&
        previous.capture.selection === LOOKGEN && (owner !== workingResults ||
          previous.capture.artifact === window.AppLive?.workingArtifactEpoch?.())) return null;
    previous?.controller?.abort();
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    const result = opts.result || kind;
    const capture = Object.freeze({ startedAt: performance.now(), kind: result, readKind: kind, owner: owner.id, stored: true, selection: LOOKGEN,
      attempt: owner.attempts.get(result), revision: owner.revisions.get(result),
      identity: window.AppLive?.artifactIdentity?.(), look: LOOKV,
      artifact: owner === workingResults ? window.AppLive?.workingArtifactEpoch?.() : null,
      signal: controller?.signal });
    owner.reads.set(kind, { capture, controller, key: opts.key, failed: false, pending: true });
    return capture;
  }
  function captureCurrent(capture) {
    if (!capture) return true;
    const owner = ownerOf(capture);
    return !!owner && !owner.closed && capture.attempt === owner.attempts.get(capture.kind) &&
      (owner !== workingResults || capture.artifact === window.AppLive?.workingArtifactEpoch?.()) &&
      (!capture.stored || owner === selectedResults && capture.selection === LOOKGEN &&
        (capture.list || capture.revision === owner.revisions.get(capture.kind) &&
        owner.reads.get(capture.readKind)?.capture === capture));
  }
  function finishRead(capture, failed = false) {
    const owner = ownerOf(capture), read = owner?.reads.get(capture?.readKind);
    if (read?.capture === capture) { read.failed = failed; read.pending = false; }
  }
  function forgetRead(kind) {
    selectedResults.reads.get(kind)?.controller?.abort();
    selectedResults.reads.delete(kind);
  }
  function retargetRead(capture, identity = capture.identity) {
    const owner = ownerOf(capture), read = owner?.reads.get(capture?.readKind);
    if (owner !== selectedResults || read?.capture !== capture ||
        identity !== window.AppLive?.artifactIdentity?.() || capture.look !== LOOKV ||
        capture.attempt !== owner.attempts.get(capture.kind) ||
        capture.revision !== owner.revisions.get(capture.kind)) return null;
    const next = Object.freeze({ ...capture, identity, selection: LOOKGEN,
      artifact: owner === workingResults ? window.AppLive?.workingArtifactEpoch?.() : null });
    read.capture = next;
    return next;
  }
  async function selectReadFunction(capture, fn) {
    if (!captureCurrent(capture)) return null;
    let identity = capture.identity;
    const switched = window.requestFunc?.(fn, {
      admit: () => captureCurrent(capture),
      loaded: data => {identity = data;}
    });
    if (!switched) return false;
    for (let k = 0; k < 30 && document.getElementById("func")?.value !== fn; k++)
      await new Promise(resolve => setTimeout(resolve, 100));
    if (document.getElementById("func")?.value !== fn) return null;
    return retargetRead(capture, identity);
  }
  function acceptResult(kind, payload, ctx) {
    const c = Object.assign({}, ctx || {});
    // a capture's bytes as received ride a non-enumerable property of its reply (sassedit.js readKtimeResponse),
    // which the clone below drops, so the context carries them to the Overview card
    if (kind === "ktime" && payload?.ktime?.receivedBytes > 0) c.receivedBytes = payload.ktime.receivedBytes;
    const capture = c.capture;
    if (!captureCurrent(capture)) return false;
    delete c.capture;             // attempt authority never enters retained view data
    if (capture) c.keep = capture.keep;
    if (c.panesPending || resultsHeld()) c.tabChoice = tabChoice;
    const fromLook = lookMeasured(payload);
    if (!c.stored && fromLook && fromLook !== LOOKV) return false;
    const owner = ownerOf(capture) || (LOOKV && !c.stored && !fromLook
      ? workingResults : selectedResults);
    owner.revisions.set(kind, (owner.revisions.get(kind) || 0) + 1);
    owner.reads.forEach(read => {
      if (read.capture.kind === kind) {
        read.controller?.abort(); read.pending = false;
        if (read.capture !== capture) read.failed = true;
      }
    });
    // Trace catalogs and waveform files are inputs to the final paint, so start them before the dispatch settles.
    if (kind === "trace" && owner === selectedResults) c.tracePrepared = prepareTraceResult(payload, c);
    if (c.clock === undefined) c.clock = capture ? capture.clock : window.BuildProfile?.clockId?.() ?? null;
    if (!c.stored && c.afterRun === undefined) c.afterRun = capture?.afterRun || RUN_AFTER || AFTER;
    // "Auto-download .ncu-rep" starts here, before the paint, so the result's first paint already wears its mark
    if (!c.stored && window.DlReady) DlReady.offer(kind, payload, c);
    if (c.compile) c.compile = freezeResult(structuredClone(c.compile));
    const result = Object.freeze({ kind, payload: freezeResult(structuredClone(payload)),
      ctx: Object.freeze(c), sequence: ++resultSequence });
    if (kind === "run" && !c.stored && typeof LaunchRules === "object") {
      LaunchRules.noteRefSets(payload?.name, payload?.verdict?.input_checks?.sets);
      window.LaunchPanel?.paintBusy?.();
    }
    if (kind === "run" && payload?.ok && payload.h5_path) {
      const ready = {pending: true, startedAt: performance.now()};
      runFiles.set(result.payload, ready);
      Promise.allSettled([confirmH5Store(null, result.payload, { fresh: !c.stored }),
        window.H5Store?.prepareRetention?.()]).finally(() => {
        ready.pending = false;
        settleResults();
      });
    }
    // A stored refresh or a patch report is not a newer result, so it never supersedes a run's file read.
    if (!c.stored && kind !== "inlineSass") owner.latest = result.payload;
    if (owner !== selectedResults || c.panesPending || kind !== "inlineSass" && resultsHeld()) {
      const document = resultDocument(), previous = owner.pending.get(kind);
      // A refused timeline/trace keeps its preceding capture, as when visible.
      const captured = kind === "ktime" ? ktimeOf(payload)
        : kind === "sasstrace" ? sasstraceOf(payload) : null;
      owner.pending.set(kind, { capture: captured ? result : previous?.document === document ? previous.capture : null,
        terminal: result, ready: !c.panesPending, attempt: capture?.attempt, document });
      if (owner === selectedResults) settleResults();
    } else { owner.pending.delete(kind); paintResult(result); }
    return true;
  }
  function paintPendingResults() {
    if (selectedResults.resuming) return;
    // Saved and working views share a document, but navigation gives the next document its own results.
    for (const [kind, entry] of selectedResults.pending)
      if (entry.document !== resultDocument()) selectedResults.pending.delete(kind);
    const ready = [...selectedResults.pending.entries()].filter(([, entry]) => entry.ready !== false);
    const pending = ready.flatMap(([, {capture, terminal}]) =>
      capture && capture !== terminal ? [capture, terminal] : [terminal]).sort((a, b) => a.sequence - b.sequence);
    ready.forEach(([kind]) => selectedResults.pending.delete(kind));
    pending.forEach(paintResult);
    // Returning from a look can paint the working result without another
    // engine event. Release its completed launch hold after that paint.
    releaseResultWaiters();
  }
  function releasePendingResult(capture) {
    const owner = ownerOf(capture), entry = owner?.pending.get(capture?.kind);
    if (!entry || entry.attempt !== capture.attempt) return false;
    if (entry.document !== resultDocument()) { owner.pending.delete(capture.kind); return false; }
    entry.ready = true;
    settleResults();
    return true;
  }
  function paintResult(result) {
    // Retained contexts are immutable; closing a clock only fills a local copy.
    if (!resultsHeld()) closeClock({...result.ctx});
    // Stored-index refreshes may arrive behind a result, but only a newer live result replaces its tab intent.
    if (!result.ctx.stored && result.kind !== "timing") resultTab = null;
    const painters = { run: paintRun, error: paintError, profile: paintProfile,
      ktime: paintKtimeResult, sasstrace: paintSassTrace, trace: paintTraceResult,
      inlineSass: paintInlineSass, timing: paintStoredTiming };
    painters[result.kind](result.payload, result.ctx);
  }
  const showRun = (r, c) => acceptResult("run", r, c);
  const showError = (r, c) => acceptResult("error", r, c);
  const showProfile = (r, c) => acceptResult("profile", r, c);
  const showKtime = (r, c) => acceptResult("ktime", r, c);
  const showSassTrace = (r, c) => acceptResult("sasstrace", r, c);
  const showTraceResult = (r, c) => acceptResult("trace", r, c);
  const showInlineSass = (r, c) => acceptResult("inlineSass", r, c);
  const showStoredTiming = (r, c) => acceptResult("timing", r, { ...c, stored: true, clock: null });
  const LOOK_PANEL_NOTE = (vid) => `<div class="se-note ov-look-head">Looking at <b>${esc(String(vid).slice(0, 10))}</b>: ` +
    "no run of this state was made in this page, so there is no output to show. " +
    "The working copy's output comes back with it (Back to working).</div>";
  const lookShort = (v) => String(v || "").slice(0, 10);
  // The saved state a result was measured from in look mode (serve/look_measure.py), else null.
  function lookMeasured(o) {
    if (!o || typeof o !== "object") return null;
    for (const x of [o, o.run, o.ktime, o.doc, o.profile_record]) {
      if (x && typeof x === "object" && x.measured_from === "look")
        return x.measured_version_id || x.version_id || o.measured_version_id || null;
    }
    return null;
  }
  function lookTag(o) {
    const v = lookMeasured(o);
    if (!v) return "";
    return ` <span class="op-lookmeasured" title="${esc("Measured from look: this result is the saved state " +
      v + "'s own frozen build, measured while looking at it. It is that state's run, never your working copy's.")}">` +
      `measured from look &middot; ${esc(String(v).slice(0, 10))}</span>`;
  }
  // "Switch to that build": a result of another build than the one on screen offers the build it ran on, asks in place
  // first, then looks at it, or goes back to working when it is the working copy. Only a version of the target on
  // screen that the catalog holds: a recording of a build this server never made has nowhere to go.
  function switchBuildTarget(vid) {
    const S = window.KSubject && KSubject.current ? KSubject.current() : null;
    const A = window.AppLive;
    if (!vid || !S || !S.file || !A || !A.versionById) return null;
    const working = A.workingState ? A.workingState(S.file) : null;
    if (vid === (S.look || working)) return null;
    // in a look the working state the page kept can lag a build made elsewhere: when the catalog's current build is
    // neither vid nor a build vid's patches stack on, vid opens as a look rather than going back to a working copy
    // moved on
    const cat = typeof VINDEX !== "undefined" && VINDEX ? VINDEX : null;
    const cur = cat && cat.aliases ? cat.aliases["current:" + String(S.file).replace(/\.json$/, "")] : null;
    const byId = (id) => ((cat && cat.versions) || []).find(v => v && v.id === id) || null;
    let onCur = !cur || cur === vid;
    for (let at = byId(vid), n = 0; !onCur && at && n < 16; n++) {
      const up = (at.lineage || {}).parent_id;
      onCur = !!up && up === cur;
      at = up ? byId(up) : null;
    }
    if (vid === working && onCur) return { vid, working: true };
    // the rule a look itself opens by (app_state.js lookBelongs): a version of this target, or its agent copy's
    return typeof lookBelongs === "function" && lookBelongs(S.file, vid) ? { vid, working: false } : null;
  }
  const switchFace = (vid) => (window.KVName ? KVName.short(vid) : lookShort(vid));
  // `face`: the button's words, kept through its question ("Go to v_3d7e" beside a result tab's picker)
  function switchBuildHtml(vid, face) {
    const t = switchBuildTarget(vid);
    return t ? ` <button type="button" class="se-btn op-switch-build" data-switch-vid="${esc(vid)}" ` +
      (face ? `data-switch-face="${esc(face)}" ` : "") +
      `title="${esc("Show " + (t.working ? "your working copy, " : "") + vid + ": the build this ran on")}">` +
      `${esc(face || "Switch to that build")}</button>` : "";
  }
  function switchAskHtml(t, face) {
    return `<span class="op-switch-ask" role="group" aria-label="Switch build"` +
      (face ? ` data-switch-face="${esc(face)}"` : "") + `>` +
      esc(t.working ? "Switch to your working copy?" : "Switch to " + switchFace(t.vid) + " (read-only)?") +
      ` <button type="button" class="se-btn op-switch-yes" data-switch-vid="${esc(t.vid)}" ` +
      `data-switch-working="${t.working ? 1 : 0}">Switch</button>` +
      ` <button type="button" class="se-btn op-switch-no" data-switch-vid="${esc(t.vid)}">Cancel</button></span>`;
  }
  // capture phase: an Overview card's own click (it opens its tab) never sees these buttons
  if (typeof document !== "undefined" && document.addEventListener) document.addEventListener("click", (e) => {
    const b = e.target && e.target.closest ? e.target.closest(".op-switch-build, .op-switch-yes, .op-switch-no") : null;
    if (!b) return;
    e.preventDefault(); e.stopPropagation();
    const vid = b.dataset.switchVid;
    const t = switchBuildTarget(vid);
    const face = (b.closest(".op-switch-ask") || b).dataset.switchFace || "";
    const swap = (el, html) => {
      const box = document.createElement("span");
      box.innerHTML = html.trim();
      const n = box.firstChild;
      if (n) { el.replaceWith(n); const f = n.querySelector ? n.querySelector(".op-switch-yes") || n : n; f.focus?.(); }
      return n || el;
    };
    if (b.classList.contains("op-switch-no"))
      swap(b.closest(".op-switch-ask") || b, switchBuildHtml(vid, face) || "<span></span>");
    else if (!t) swap(b.closest(".op-switch-ask") || b, "<span></span>");     // the screen moved: nowhere to go now
    else if (b.classList.contains("op-switch-build")) swap(b, switchAskHtml(t, face));
    // the working copy moved since the question: asked again in the new words, never answered for the old ones
    else if (String(+t.working) !== b.dataset.switchWorking) swap(b.closest(".op-switch-ask") || b, switchAskHtml(t, face));
    else {
      const S = KSubject.current(), ask = b.closest(".op-switch-ask") || b;
      // an answered question closes before the page moves, so a page kept aside (Back to working) never brings it back
      const close = (at) => swap(at, switchBuildHtml(vid, face) || "<span></span>");
      const go = (look) => KSubject.navigate({ file: S.file, kernel: S.func || null, look });
      if (!t.working) { close(ask); go(t.vid); }
      // back to working only when the serve still says that build is the working copy; else that build, as a look.
      // While it is asked the question is a short wait, so a second press or a Cancel has nothing to act on, and an
      // answer for a page that has since moved (another kernel, another look) goes nowhere.
      else if (window.AppLive && AppLive.workingNow) {
        const wait = swap(ask, `<span class="op-switch-ask">${KElapsed.wait("Switching…")}</span>`);
        AppLive.workingNow(S.file).then((w) => w, () => null).then((w) => {
          const N = KSubject.current();
          close(wait);
          if (N && N.file === S.file && (N.look || null) === (S.look || null)) go(w === t.vid ? null : t.vid);
        });
      }
      else { close(ask); go(null); }
    }
  }, true);
  const RESULT_REGIONS = ["ovBody", "waveTitle", "waveSeeded", "waveCtl", "waveVs", "waveBanner",
    "waveMeta", "waveLegend", "waveNote", "waveGrid", "waveRuns", "ktRuns", "ktProgress", "ktSeeded",
    "ktMeta", "ktShards", "ktVsMode", "ktVs", "ktWithheld", "ktHost", "ktHostBCap", "ktHostB",
    "stRuns", "stMeta", "stHost", "profRuns", "opProfBody", "timing", "stdout", "details"];
  const resultNode = key => ["timing", "stdout", "details"].includes(key) ? tabEl(key) : $(key);
  const resultRoot = key => {
    const node = resultNode(key);
    return key === "waveGrid" && node?.parentNode?.classList?.contains("wv-frame") ? node.parentNode : node;
  };
  let resultTemplates = null, widgetSequence = 0;
  function snapshotResultTemplates() {
    const grid = $("waveGrid"), frame = resultRoot("waveGrid");
    if (grid && !$("waveBanner") && frame?.parentNode?.insertBefore) {
      const banner = document.createElement("div");
      banner.id = "waveBanner";
      frame.parentNode.insertBefore(banner, frame);
    }
    resultTemplates = new Map(RESULT_REGIONS.map(key => [key, resultNode(key)?.cloneNode?.(true)]));
  }
  function exchangeResultDOM(from, to) {
    if (!resultTemplates) return;
    const active = document.activeElement;
    from.focus = RESULT_REGIONS.some(key => resultRoot(key)?.contains(active)) ? active : null;
    from.scroll = new Map();
    const held = new Map();
    for (const key of RESULT_REGIONS) {
      const node = resultRoot(key), next = to.dom?.get(key) || resultTemplates.get(key)?.cloneNode(true);
      if (node) for (const el of [node, ...node.querySelectorAll?.("*") || []])
        if (el.scrollTop || el.scrollLeft) from.scroll.set(el, [el.scrollLeft, el.scrollTop]);
      if (node && next) { held.set(key, node); node.replaceWith(next); }
    }
    from.dom = held;
    to.dom = null;
  }
  function disposeResultView(owner) {
    owner.closed = true;
    owner.reads.forEach(read => read.controller?.abort());
    const view = owner.view;
    cancelResultHover(view);
    view.WF?.dispose(); view.KT?.dispose(); view.ST?.dispose(); view.VS.ktB?.dispose();
    owner.dom?.clear(); owner.scroll?.clear(); owner.reads.clear(); owner.pending.clear();
  }
  function suspendResultView(owner) {
    owner.reads.forEach(read => {
      if (read.pending) { read.interrupted = true; read.controller?.abort(); }
    });
    cancelResultHover(owner.view);
    owner.view.KT?.setFullWindow(false);
  }
  function cancelResultHover(view) {
    const pending = view.KTHOVERT;
    if (pending) {
      if (pending.frame) cancelAnimationFrame(pending.id);
      else clearTimeout(pending.id);
    }
    view.KTHOVERT = null; view.KTHOVERQ = null;
  }
  function resumeResultView(owner) {
    onProfilePair(); onPair();
    // a card held aside while history was on screen missed any change to "auto-download" meanwhile
    syncAutoDl();
    const interrupted = kind => {
      const read = owner.reads.get(kind), c = read?.capture;
      if (!read?.interrupted) return false;
      read.interrupted = false;
      return c.attempt === owner.attempts.get(c.kind) && c.revision === owner.revisions.get(c.kind);
    };
    if (interrupted("profileCompare") && CUR.profile?.ok)
      wireNcuVs(profBody(), CUR.profile, CUR.profileCtx);
    const resumeKtime = ["ktimeCompare", "ktimeB"].map(interrupted).some(Boolean);
    if (resumeKtime) {
      VIEW.VS.ktBRun = null;
      const host = ktVsHost();
      if (host) host.dataset.mode = "";
      paintKtimeVs();
    }
    if (interrupted("traceCompare")) { const host = waveVsHost(); if (host) host.dataset.key = ""; paintWaveVs(); }
    if (interrupted("timingCompare")) { VIEW.PAIR.tm.key = null; paintTiming(); }
    if (interrupted("storedIndex")) {
      const S = window.KSubject?.current?.();
      const arrival = VIEW.STORED.arrival;
      VIEW.STORED.key = "";
      if (S?.file) arriveStored(String(S.file).replace(/\.json$/, ""), S.func || "", arrival);
    }
  }
  // What the SASS trace tab says in place of "show lanes" in the preview, for a visitor and for a person in line, who
  // has an account already. The preview's snapshot holds the capture's first page only, so
  // there the tab offers no other warp, lane set or page and says why (docs/VISITOR_PREVIEW.md "What degrades").
  const PREVIEW_NO_FETCH = "Loading more needs an account.";
  const LINE_NO_FETCH = "Loading more needs your own workspace.";
  // Those words, or "" where the tab loads pages (sasstrace.js opts.noFetch). Panes.preview() is the page's one test
  // of a preview, a page in preview by its status alone included. A page that names its person (data-kg-person) is
  // never one, so when their session runs out the controls stay, and the next read reaches the door's 401 and the
  // sign-in page.
  function traceNoFetch() {
    return !Panes.preview() ? "" : window.KLine && KLine.on() ? LINE_NO_FETCH : PREVIEW_NO_FETCH;
  }
  function mountResultWidgets(owner) {
    const view = owner.view, live = () => !owner.closed && owner === selectedResults;
    if (window.Waveform && $("waveGrid")) view.WF = Waveform.create({
      gridEl: $("waveGrid"), controlsEl: $("waveCtl"), metaEl: $("waveMeta"),
      titleEl: $("waveTitle"), infoEl: $("waveLegend"), bannerHost: $("waveBanner") || tabEl("waveform"), scrollHint: true,
      onRender: (grid, {hasParts}) => { if (live() && hasParts) { Panes.wireHover(grid); Panes.highlightPart(null); } },
    });
    if (window.Ktimeline && $("ktHost")) {
      wireKtimeRuns(); wireKtimeShards();
      view.KT = Ktimeline.create({
        // no metaEl: the capture's name is the last chip of the results line, not a line of its own (ktpanel.js metaChip)
        hostEl: $("ktHost"), ownerKey: "output" + (++widgetSequence),
        screen: () => live() && ktimeMatchesSass() && !ktimeView(),
        onPick: info => { if (live()) wireKtimePick(info); },
        onHover: (info, o) => { if (live()) wireKtimePick(info, {hover: true, highlight: !o || o.highlight !== false}); },
        onFollow: info => { if (live()) wireKtimeFollow(info); },
        rowsShown: () => (live() ? ktimeRowsShown() : null),
        onGoto: q => { if (live()) ktimeGoto(q); },
        onView: () => { if (live()) paintKtimeGutter(); },
        onViewMode: v => { if (live()) setTimelineOnly(!!v?.timelineOnly); },
        // The bar's Capture button in Timeline only presses the tab's own capture button, which that mode hides.
        // It answers why when that button cannot start a capture now (one is running, or its own reason).
        onCapture: () => {
          if (!live()) return "";
          const b = $("opLaunchNow");
          if (b && !b.disabled && b.dataset.launchVerb === "ktime") { b.click(); return ""; }
          return b?.title || "A capture cannot start now.";
        },
      });
      paintKtime();
    }
    if (window.SassTrace && $("stHost")) {
      wireSassTraceRuns(); wireProfileRuns();
      view.ST = SassTrace.create({
        hostEl: $("stHost"), metaEl: $("stMeta"),
        onHover: info => { if (live()) sasstraceLight(info, true); },
        onPick: info => { if (live()) sasstraceLight(info, false); },
        onFetch: async q => {
          const rid = owner.slots.sasstrace?.run_id;
          if (!live() || !rid || !window.SassEdit?.fetchSassTracePage) return null;
          const capture = beginRead("sasstracePage", {result: "sasstrace"});
          const reply = await SassEdit.fetchSassTracePage({run_id: rid, ...q}, {signal: capture.signal});
          const current = captureCurrent(capture);
          finishRead(capture, !current || !reply);
          return current ? reply : {discarded: true};
        },
        noFetch: traceNoFetch,
        onFormat: (v, ints) => {
          if (!live()) return;
          KSettings.set("sasstrace.format", v);
          if (ints) KSettings.set("trace.intFormat", ints);
        },
        subexpr: (pc, sass) => live() ? sasstraceSubexpr(pc, sass) : null,
        onSource: info => { if (live()) sasstraceSource(info, "link"); },
        onJump: v => { if (live()) KSettings.set("trace.jumpSource", v); },
        onWide: v => { if (live()) KSettings.set("sasstrace.wide", v); },
        onColumns: cfg => { if (live()) KSettings.set("sasstrace.columns", cfg); },
        emptyHtml: () => live() ? sasstraceEmptyHtml() : "",
        // the capture again, with the ring (and read-back) the serve says keeps every record; the press is a
        // verb press, so a refusal says why on the verdict line
        onRecapture: (keys) => {
          if (!live() || !window.LaunchPanel?.launch) return;
          let params = null;
          try { params = LaunchPanel.paramsOf("sass_trace"); } catch (e) { return; }
          LaunchPanel.launch("sass_trace", { params: { ...params, ...keys }, trigger: "room for every record" });
        },
      });
      view.ST.setFormat(KSettings.get("sasstrace.format"), KSettings.get("trace.intFormat"));
      view.ST.setJump(KSettings.get("trace.jumpSource"));
      view.ST.setWide(KSettings.get("sasstrace.wide"));
      view.ST.setColumns(KSettings.get("sasstrace.columns"));
    }
  }
  function followLook(d) {
    if (!d?.file) return;
    const want = d.look || null;
    if (want === LOOKV) {
      if (selectedResults.resuming && d.phase !== "prepare") {
        selectedResults.resuming = false;
        paintPendingResults();
        resumeResultView(selectedResults);
      }
      return;
    }
    const previous = selectedResults, previousTab = VIEW.TAB;
    suspendResultView(previous);
    LOOKV = want; LOOKGEN++;
    selectedResults = want ? resultOwner() : workingResults;
    if (want) selectedResults.view.TAB = previousTab;
    exchangeResultDOM(previous, selectedResults);
    syncHeadUp();
    if (previous !== workingResults) disposeResultView(previous);
    CUR = selectedResults.slots; VIEW = selectedResults.view; bindTiming(); bindParts();
    if (want) {
      mountResultWidgets(selectedResults);
      const sd = tabEl("stdout"), det = tabEl("details");
      if (sd) sd.innerHTML = LOOK_PANEL_NOTE(want);
      if (det) det.innerHTML = keptCardsHtml() + LOOK_PANEL_NOTE(want);
      paintProfileEmpty(true); paintTiming(); paintOverview(); paintResting();
    } else {
      VIEW.KT?.activate();
      settleHeldRun();
      if (workingResults.verdict?.kind === "result") setVerdict(workingResults.verdict.html, "result", workingResults.verdict.source);
      else paintStoredVerdict();
      followWorking({state: WORKV, file: WORKFILE});
      workingResults.resuming = d.phase === "prepare";
      if (!workingResults.resuming) { paintPendingResults(); resumeResultView(workingResults); }
      paintKtimeGutter();
    }
    setTimelineOnly(!!VIEW.KT?.timelineOnlyShown());
    paintTabs();
    if (selectedResults.focus?.isConnected) selectedResults.focus.focus({preventScroll: true});
    selectedResults.scroll?.forEach(([left, top], el) => {
      if (el.isConnected) { el.scrollLeft = left; el.scrollTop = top; }
    });
  }
  // The working state moved (kscope:working): other states' results go and its stored runs are read; a look only notes it.
  const vidsOf = (o) => (o ? [o.measured_version_id, o.version_id,
                                o.run && o.run.measured_version_id, o.run && o.run.version_id]
    .filter(Boolean) : []);
  // A capture that rode a build (a run or a profile, by its run id) is that build's when the build says so
  // (runBuilt), whatever the bytes' hash says. Its "earlier build" mark is read from here whenever it paints.
  const RUN_BUILD = new Map();
  const runBuildOf = (o) => (o && o.run_id && RUN_BUILD.get(o.run_id)) || null;
  // Why a capture that rode a build is not the state on screen, or null: its builds' verdict, else, read from the
  // screen at paint time, a SASS patch on top of the build (the capture ran its unpatched cubin).
  const earlierOf = (o) => (runBuildOf(o) || {}).why || (o && HELD_RUN && HELD_RUN.run === o ? HELD_WHY : null) ||
    (o && o.phase_a && window.AppLive?.activePatch?.() ? "This result ran the build without the SASS patch on screen."
      : null);
  // Its build decides, else the measured version, else the cubin, else the version id of an unpatched result (a
  // patched one names its base).
  function measured(o, v) {
    if (!o || !v) return false;
    const built = runBuildOf(o);
    if (built) return !built.why && built.vid === v;
    const r = o.run || {};
    const mv = o.measured_version_id || r.measured_version_id;
    if (mv) return mv === v;
    const cub = o.cubin_sha256 || r.cubin_sha256 || o.dispatched_cubin_sha256;
    const d = window.AppLive && AppLive.versionById ? AppLive.versionById(v) : null;
    const want = d && d.hashes && d.hashes.cubin_sha256;
    if (cub && want) return cub === want;
    const vid = o.version_id || r.version_id;
    const pid = Number(o.patch_id != null ? o.patch_id : r.patch_id) || 0;
    const stackPatched = /^p[1-9]/.test(String(o.stack_version || r.stack_version || ""));
    return vid === v && !pid && !stackPatched;
  }
  // The run's .h5 stays open in the H5 Explorer, whose card says when it measured another build.
  function dropRun() {
    CUR.run = null; CUR.runCtx = null; CUR.runKey = ""; CUR.runVid = null;
  }
  // A run of a newer build of the kernel on screen is on its way: the edit loop's build or inline-SASS patch is in
  // flight with a run armed after it, or that run is out. Until it lands the last run stays, its card and tabs marked
  // "earlier build" (earlierOf), rather than dropped; the loop's end (kscope:loop) drops it if no run replaced it.
  let HELD_RUN = null;          // {run, file}: a run a state move kept on screen for the build's own run
  const HELD_WHY = "This run measured an earlier build of this source; this build's own run is on its way.";
  function runPending() {
    const L = window.LiveEdit;
    const m = L && L.armedMode ? L.armedMode() : "";
    if (m !== "run" && m !== "time") return false;
    const doc = L.subject ? L.subject().file : null;
    if (!doc || doc !== curFile()) return false;
    const bi = window.LaunchPanel && LaunchPanel.busyInfo ? LaunchPanel.busyInfo() : null;
    return !!((L.isBusy && L.isBusy()) || (L.inlineSassBusy && L.inlineSassBusy()) || (L.loopOpen && L.loopOpen()) ||
              (OB.isBusy() && bi && (bi.verb === "run" || bi.verb === "time")));
  }
  // Keep the drawn result through pane adoption. Its model may receive a stored-index refresh, an early
  // run and a patch report before the final panes and timings exist; none of those is a new result to draw yet.
  let resultHold = null, resultReveal = null, resultTab = null, drawnSubject = "";
  const resultWaiters = new Set();
  const runFiles = new WeakMap();
  // Publishing a build may rename its artifact while keeping the same source document selected.
  const resultSubject = () => JSON.stringify([window.LiveEdit?.generation?.() ?? curFile(),
    window.KSubject?.current?.().func, LOOKV]);
  // the kernel and function on screen, whatever its state or build: what a remembered empty answer belongs to
  const kernelNow = () => JSON.stringify([curFile(), window.KSubject?.current?.().func]);
  // Overview answers follow the selected source through an owned artifact rename; resting words stay file-bound.
  const overviewMemoryKey = () => JSON.stringify([window.LiveEdit?.generation?.() ?? curFile(),
    window.KSubject?.current?.().func]);
  function resultsPending() {
    const live = window.LiveEdit;
    return live?.subject?.().file === curFile() &&
      live.resultsPending?.();
  }
  function resultsHeld() {
    const subject = resultSubject();
    if (LOOKV || subject !== drawnSubject) { resultHold = null; resultReveal = null; resultTab = null; return false; }
    const clock = window.BuildProfile?.current?.();
    // Only the newest accepted result's own file read holds the paint, and only while that result is drawn or waits
    // to be drawn on this document. A newer result of any kind, a drop or a document switch lets go of an older
    // run's unanswered read, which may never be answered.
    const latest = selectedResults.latest;
    const kept = latest === CUR.run || [...selectedResults.pending.values()]
      .some(entry => entry.terminal.payload === latest && entry.document === resultDocument());
    const filePending = kept && !!runFiles.get(latest)?.pending;
    const pending = resultsPending();
    // A build keeps the hold through its panes; an accepted reply also retains its dispatch and file facts.
    if (pending || filePending) resultHold = {subject,
      clock: pending ? (clock?.id ?? resultHold?.clock ?? null) : resultHold?.clock ?? null};
    if (!resultHold) return false;
    return !!(pending || filePending);
  }
  function settleResults() {
    if (resultsHeld()) { releaseResultWaiters(); return; }
    paintPendingResults();
    if (!resultHold) { releaseResultWaiters(); return; }
    resultHold = null;
    const verdict = selectedResults.verdict;
    paintTiming();
    paintOverview();
    if (verdict && verdict.source !== "progress") setVerdict(verdict.html, verdict.kind, verdict.source);
    if (resultReveal === resultSubject()) { resultReveal = null; reveal(); }
    const tab = resultTab;
    resultTab = null;
    if (tab?.subject === resultSubject()) selectTab(tab.name);
    releaseResultWaiters();
  }
  function releaseResultWaiters() {
    for (const waiter of resultWaiters) {
      if (waiter.files.some(file => file.pending)) continue;
      // Release this press after its accepted result paints. A superseding clock owns its own holds.
      const dispatch = waiter.clock != null ? window.BuildProfile?.e2e?.(waiter.clock) : null;
      if (dispatch && !dispatch.superseded &&
          [...workingResults.pending.values()].some(entry => entry.terminal.ctx.clock === waiter.clock)) continue;
      resultWaiters.delete(waiter);
      waiter.done();
    }
  }
  function afterResultsSettled(done, clock) {
    // Engines and build loops release their own holds. Only their accepted result's file facts may still be out;
    // a newer build or loop on this document must never keep an older operation's hold alive.
    const results = [CUR.runCtx?.clock === clock ? CUR.run : null,
      ...[...workingResults.pending.values()].filter(entry => entry.terminal.ctx.clock === clock)
        .map(entry => entry.terminal.payload)];
    resultWaiters.add({done, clock, files: results.map(result => runFiles.get(result)).filter(Boolean)});
    settleResults();
  }
  // A capture's automatic tab switch waits for the same final paint as its verdict and results.
  function revealResult(name) {
    if (resultsHeld()) {
      resultReveal = resultSubject();
      resultTab = {subject: resultSubject(), name};
      return;
    }
    reveal(); selectTab(name);
  }
  // A loop with no replacement run finishes the state move's removal of the earlier run.
  function settleHeldRun() {
    if (runPending() || CUR !== workingResults.slots) return;
    const held = HELD_RUN;
    HELD_RUN = null;
    if (held && CUR === workingResults.slots && CUR.run === held.run && held.file === curFile()) {
      dropRun();
      if (selectedResults.verdict?.kind === "result") selectedResults.verdict.kind = "idle";
      paintTiming(); paintOverview(); paintStoredVerdict();
    }
  }
  function followWorking(d) {
    let arrival = null;           // {held, prev}: what the state move keeps on screen until its arrival lands
    const v = (d && d.state) || null;
    const file = (d && d.file) || null;
    if (!v || (!LOOKV && v === workingResults.state?.state && file === workingResults.state?.file)) return;
    const from = file === workingResults.state?.file ? workingResults.state.state : null;     // a new file starts clean
    // results painted while the state was unknown are filtered like a real change once it resolves
    const wasUnknown = !!(VIEW.STORED.unknown && file && file === curFile());
    WORKV = v;
    WORKFILE = file;
    if (LOOKV) return;
    workingResults.state = {state: v, file};
    if (from || wasUnknown) {
      VIEW.STORED.unknown = false;
      // readers in flight answer for the state they were asked for: their replies are dropped
      LOOKGEN++;
      const keep = (o) => measured(o, v);
      // A capture that rode a build is never dropped by a state move: the paint says which build it measured.
      const keepRode = (o) => !!(o && o.phase_a) || keep(o);
      // The build that made this state runs next (its armed run): the last run stays, marked an earlier build's,
      // until that run lands or the loop ends without one (settleHeldRun), so the tab never shows "No results yet"
      // between them.
      HELD_RUN = null;
      if (!keepRode(CUR.run)) {
        if (CUR.run && runPending()) HELD_RUN = { run: CUR.run, file };
        else dropRun();
      }
      // A stored capture of another build than the last state (a recording, read from disk) is another build's in
      // this state too: it stays until this state's stored listing lands, which keeps it while it names the same run
      // for its kind and drops it otherwise (reconcileHeld), so a state move does not blank its card and read the
      // same capture back. One the last state measured goes now, as before.
      const other = (...os) => !!from && os.every((o) => !measured(o, from));
      const held = {};
      if (CUR.profile && !keepRode(CUR.profile)) {
        if (CUR.profile.stored && other(CUR.profile)) held.profile = CUR.profile;
        else { CUR.profile = null; CUR.profileKey = ""; CUR.profileVid = null; CUR.profileCtx = null; }
      }
      if (CUR.ktime && !keep(CUR.ktime) && !keep(CUR.ktimeCtx)) {
        if ((CUR.ktimeCtx || {}).stored && other(CUR.ktime, CUR.ktimeCtx)) held.ktime = CUR.ktime;
        else { CUR.ktime = null; CUR.ktimeCtx = null; CUR.ktimeKey = ""; CUR.ktimeStale = null; CUR.ktimeRun = null; }
      }
      if (CUR.sasstrace && !keep(CUR.sasstrace.doc) && !keep(CUR.sasstrace.ctx)) {
        if ((CUR.sasstrace.ctx || {}).stored && other(CUR.sasstrace.doc, CUR.sasstrace.ctx)) held.sasstrace = CUR.sasstrace;
        else CUR.sasstrace = null;
      }
      arrival = { held };
      // A value trace stays: app.js labels it "other build" when it is not this state's.
      CUR.storedTiming = null; CUR.error = null;
      VIEW.KTLOADING = null;
      const b = profBody();
      if (b && !CUR.profile) { b.innerHTML = ""; paintProfileEmpty(true); }
      if (VIEW.ST && !CUR.sasstrace) VIEW.ST.setData(null, null, {});
      if (VIEW.WF && !CUR.trace && VIEW.WF.clear) VIEW.WF.clear();
      // A retained capture keeps its own headline, never another capture's removed measurement.
      // An inline SASS or error line goes with the run, as before: its report is not judged against the new state, so
      // an undone patch never keeps saying "patched"
      const sv = selectedResults.verdict, slot = verdictSlot(sv?.source);
      if (sv?.kind === "result" && !CUR[slot === "inlineSass" || slot === "error" ? "run" : slot]) sv.kind = "idle";
      // a run's, a profile's or a Warp timeline's line that stays takes or drops its mark for the new state (setVerdict)
      else if (sv?.kind === "result" && !OB.isBusy() && (slot === "run" || slot === "profile" || slot === "ktime") &&
               sv.marked !== !!(slot === "ktime" ? otherVersionOf("ktime", CUR.ktimeRun) : earlierOf(CUR[slot])))
        setVerdict(sv.html, "result", sv.source);
      // a stored Warp timeline of the new state keeps no staleness saved for another one
      if (CUR.ktime && CUR.ktimeRun && RUN_VERSIONS.get(CUR.ktimeRun) === v) CUR.ktimeStale = null;
      sasstraceFollowListing();       // a kept SASS trace's other-build mark is judged for the new state
      markProfileOther();             // and a kept profile's
      paintKtime(); paintTiming(); paintOverview(); paintStoredVerdict();
    }
    // the next arrival reads this state's runs; the cards of the last read stay until it lands (storedSummary)
    // (a read that had not landed yet hands on the cards it was still showing)
    const st = VIEW.STORED;
    if (arrival && st.key) arrival.prev = !st.landed && st.prev && st.prev.key === st.key ? st.prev
      : { key: st.key, lookTop: st.lookTop, run: st.run, ktime: st.ktime, sasstrace: st.sasstrace };
    VIEW.STORED.key = "";
    const S = window.KSubject && KSubject.current ? KSubject.current() : null;
    if (S && S.file) arriveStored(String(S.file).replace(/\.json$/, ""), S.func || "", arrival);
    else if (arrival) reconcileHeld(arrival.held, null);
  }
  // A state move's held stored captures, once its listing landed: each stays while the listing's newest run of its
  // kind is the same run, else it goes as the move would have dropped it. `newest` null: no listing, all go.
  function reconcileHeld(held, newest) {
    const W = workingResults.slots, V = workingResults.view;
    if (!held) return;
    const same = (kind, runId) => !!(newest && newest[kind] && runId && newest[kind].run_id === runId);
    let changed = false;
    if (held.profile && W.profile === held.profile && !same("profile", W.profile.run_id)) {
      W.profile = null; W.profileKey = ""; W.profileVid = null; W.profileCtx = null; changed = true;
      const b = CUR === W ? profBody() : null;
      if (b) { b.innerHTML = ""; paintProfileEmpty(true); }
    }
    if (held.ktime && W.ktime === held.ktime && !same("ktime", (W.ktimeCtx || {}).run_id)) {
      W.ktime = null; W.ktimeCtx = null; W.ktimeKey = ""; W.ktimeStale = null; W.ktimeRun = null; changed = true;
    }
    if (held.sasstrace && W.sasstrace === held.sasstrace && !same("sasstrace", (W.sasstrace.ctx || {}).run_id)) {
      W.sasstrace = null; changed = true;
      if (V.ST) V.ST.setData(null, null, {});
    }
    if (changed && CUR === W) { paintKtime(); paintOverview(); paintTabs(); }
  }
  // undefined when not looking; else the newest run id that measured the looked state, or null.
  function lookRunId(kind) {
    const v = STATEV();
    if (!v || (!LOOKV && VIEW.STORED.look !== v && VIEW.STORED.key)) return undefined;
    if (VIEW.STORED.look !== v || !VIEW.STORED.lookRows) return null;
    const r = (VIEW.STORED.lookRows[kind] || [])[0];
    return r ? r.run_id : null;
  }
  // The state on screen's own stored rows of `kind`: its listing's, else, while that listing is out, the captures of
  // yours that listFresh kept for it (arriveStored puts them in front of the listing's rows when it lands).
  // null when the rows read are another state's.
  function ownRows(kind) {
    const st = VIEW.STORED;
    if (st.look !== STATEV()) return null;
    return st.lookRows ? st.lookRows[kind] || [] : (st.freshRows || {})[kind] || [];
  }
  function lookFilter(kind, runs) {
    const v = STATEV();
    if (!v || !Array.isArray(runs) || (!LOOKV && VIEW.STORED.look !== v)) return runs;
    const ok = new Set((ownRows(kind) || []).map((r) => r && r.run_id));
    return runs.filter((r) => r && ok.has(r.run_id));
  }
  // Each listed run's version (run id -> the version it measured), from the stored listings' rows, a tutorial
  // recording's left out (its own label names its build): a result on screen keeps its version while a listing
  // reloads. A run's version never changes, so an entry is never dropped.
  const RUN_VERSIONS = new Map();
  // The run ids of captures the serve did not keep (`persisted: false`, listFresh): no listing will ever hold them.
  const NOT_KEPT = new Set();
  // Another version `vid` as the marks say it: {vid, gone}, `gone` when the store no longer holds it.
  const otherOfVid = (vid) => ({ vid, gone: !(window.AppLive && AppLive.versionById && AppLive.versionById(vid)) });
  // The other version a run measured, {vid, gone}, else null (docs/OUTPUT_PANE.md "Earlier results of other
  // versions"): one listed with a version that is not the state on screen, unless the state's own listing matched it
  // (the same bytes). A fresh capture is listed with none. `gone`: the store no longer holds that version. `bytes`: a
  // run listed under the state on screen that its listing did not match measured other bytes of it, and `patch` names
  // the SASS patch it ran under ("p1") when its stored row does.
  function otherVersionOf(kind, runId) {
    const v = STATEV(), vid = runId ? RUN_VERSIONS.get(runId) : null, st = VIEW.STORED;
    if (!vid || !v) return null;
    const own = st.look === v && st.lookRows ? st.lookRows[kind] || [] : null;
    if (own && own.some((r) => r && r.run_id === runId)) return null;
    // a capture the serve did not keep is never in its state's listing, so its absence there says nothing
    if (vid === v) return own && !NOT_KEPT.has(runId) ? { vid, gone: false, bytes: true,
      patch: patchOf(((st.history || {})[kind] || []).find((r) => r && r.run_id === runId)) } : null;
    return otherOfVid(vid);
  }
  // A result tab's picker: `own`, this state's runs the tab's list kept (lookFilter), and in the working state the
  // function's stored runs of every version the stored listing named (its `history`), newest first, at most 50, each
  // as {run, other} (otherVersionOf). A look lists only its own state's runs.
  function pickerEntries(kind, own) {
    const st = VIEW.STORED, others = !LOOKV && st.look === STATEV() && st.history ? st.history[kind] || [] : [];
    const seen = new Set(own.map((r) => r && r.run_id));
    const runs = own.concat(others.filter((r) => r && !seen.has(r.run_id)));
    if (others.length) runs.sort((a, b) => whenMs(b.created_at) - whenMs(a.created_at));
    return runs.slice(0, 50).map((run) => ({ run, other: otherVersionOf(kind, run.run_id) }));
  }
  // The SASS patch a stored run ran under, as its row names it ("p1"), else null.
  const patchOf = (r) => (!r ? null : r.stack_version && !["original", "p0"].includes(r.stack_version)
    ? String(r.stack_version) : r.patch_id ? "p" + r.patch_id : null);
  // A capture of yours that just landed (`reply`): of the state on screen, its picker lists it (lookFilter) before the
  // next listing, as a listed run newest of all (`words`: the listing's fields its picker reads, such as its verdict);
  // of another (a press collected after the working copy moved), it is that version's run. One that lands while the
  // state's listing is out is kept for it (ownRows), since that listing may not hold it. One the serve did not store
  // (`persisted: false`) is no stored run.
  function listFresh(kind, runId, reply, words) {
    // a capture's version_id is the build it was made from, under any SASS patch on it: only what it measured counts
    const vid = reply && reply.measured_version_id, st = VIEW.STORED;
    if (runId && reply && reply.persisted === false) NOT_KEPT.add(runId);
    // another version's capture keeps its version, stored or not, so its marks say whose it is (otherVersionOf)
    if (runId && vid && vid !== STATEV()) { RUN_VERSIONS.set(runId, vid); return; }
    if (reply && reply.persisted === false) return;
    if (!runId || !STATEV() || st.look !== STATEV()) return;
    if (!st.lookRows && !st.freshRows) st.freshRows = {};
    const all = st.lookRows || st.freshRows;
    const rows = all[kind] || (all[kind] = []);
    if (!rows.some((r) => r && r.run_id === runId))
      rows.unshift(Object.assign({ run_id: runId, state_match: "exact",
                                   created_at: (reply && reply.created_at) || new Date().toISOString() }, words));
  }
  // The one sentence another version's result is marked with, in its chip's hover and its tab's.
  // A row of the version on screen its listing did not match names its SASS patch when it ran under one; without one
  // its bytes differ for a reason the row does not record (a launch plan's defines, unroll or flags rebuild the kernel
  // under one version_id too), so the words blame nothing.
  const otherBuildNote = (o) => (o.bytes
    ? (o.patch ? `Measured on ${o.vid} with SASS patch ${o.patch}, which is not applied now`
      : `Measured on another build of ${o.vid}`)
    : `Measured on ${o.vid}${o.gone ? ", which is no longer stored" : ""}: another build than the one on screen`) +
    ", so it lights no rows in the SASS and Source panes";
  const otherBuildChip = (o) => (o ? " " + staleChip("other build", otherBuildNote(o)) : "");
  // why the profile on screen is another version's, or null (its card, tab and Overview card say it)
  const profileOther = () => { const o = CUR.profile && otherVersionOf("profile", CUR.profile.run_id); return o ? otherBuildNote(o) : null; };
  // Beside a result tab's picker (`el`), for another version's result on screen (`o`, as otherVersionOf says it): the
  // button that opens that version, or its question while that is open, so a repaint of the picker never closes it.
  function goToHtml(o, el) {
    const face = o && "Go to " + switchFace(o.vid);
    const ask = el && el.querySelector(".op-switch-ask[data-switch-face]");
    if (ask && ask.dataset.switchFace === face) return " " + ask.outerHTML;
    return o && !o.gone && !o.bytes ? switchBuildHtml(o.vid, face) : "";
  }
  const otherBuildHtml = (kind, runId, el) => goToHtml(otherVersionOf(kind, runId), el);
  // A timed run the Kernel time card shows from the bench ledger (storedTimingRun) that is not of the build on screen,
  // {vid, gone} as otherVersionOf says it, else null: judged at each paint by its build's bytes, as the ledger's own
  // pick is (sassedit.js onThisBuild), since a ledger row is no run the stored listing names.
  function timingOther(st) {
    const vid = st && st.version_id;
    if (!vid || vid === STATEV() || !window.SassEdit || !SassEdit.onThisBuild || SassEdit.onThisBuild(st)) return null;
    return otherOfVid(vid);
  }
  const timingOtherWhy = () => { const o = timingOther(storedTimingLive()); return o ? otherBuildNote(o) : null; };
  // the Overview look block's row -> the measure its button presses
  const LOOK_MEASURE_KIND = { overview: "time", ktime: "ktime", waveform: "trace", sasstrace: "sasstrace",
                              profile: "profile" };
  const LOOK_MATCH = { exact: "this state's own build",
                       probable: "recorded for this state, but with no cubin hash to prove it" };
  function lookOverviewHtml(L) {
    const at = esc(lookShort(L.vid));
    const KINDS = [["overview", "Last run", "sassrun"], ["ktime", "Warp timeline", "ktime"],
                   ["waveform", "CUDA trace", null], ["sasstrace", "SASS trace", "sasstrace"],
                   ["profile", "NCU profile", "profile"]];
    const head = L.noServe
      ? "The serve has not answered, so the runs stored for this state cannot be listed. Reload the page once it runs."
      : L.pending ? KElapsed.wait("Reading the runs stored for this state…", L.startedAt)
      : `Results stored for <b>${at}</b>. Each names its run and how it matched this state.`;
    const rows = KINDS.map(([tab, label, kind]) => {
      const r = kind && L.rows ? L.rows[kind] : null;
      if (!r) return `<tr class="ov-look-none" data-tab="${tab}"><th>${esc(label)}</th>` +
        `<td colspan="2" class="se-note">${L.pending || L.noServe ? "&mdash;" : "not measured at " + at}</td>` +
        // Measure this state (lookmeasure.js) runs its frozen build, or traces its frozen source
        (!L.pending && !L.noServe && LOOK_MEASURE_KIND[tab]
          ? `<td><button type="button" class="se-btn ov-look-run" data-measure="${LOOK_MEASURE_KIND[tab]}" ` +
            `title="Measure ${at} as it is: its own frozen build, on the GPU; your working copy stays as it was">` +
            `Measure ${at}</button></td></tr>`
          : `<td></td></tr>`);
      const m = r.state_match === "exact" ? "exact" : "probable";
      const what = r.verdict ? plainWords(String(r.verdict)).slice(0, 90)
        : (r.ok === false ? "failed" : "ran");
      const med = typeof r.median_us === "number" ? fmtUs(r.median_us) + " · " : "";
      return `<tr data-tab="${tab}"><th>${esc(label)}</th><td>${esc(med + what)}</td>` +
        `<td class="se-note">${esc([r.run_id, r.created_at ? ((typeof fmtWhenFull === "function" && fmtWhenFull(r.created_at)) ||
                                                              String(r.created_at).replace("T", " ")).slice(0, 16) : "",
                                    ResultGpu.name(r.gpu_type, r.device || r.gpu) || ""].filter(Boolean).join(" · "))}</td>` +
        `<td><span class="ov-look-m ov-look-${m}" title="${esc(LOOK_MATCH[m])}">${m}</span>${lookTag(r)}</td></tr>`;
    }).join("");
    const n = L.unmatched || 0;
    return `<div class="ov-look"><div class="ov-look-head">${head}</div>` +
      `<table class="ov-look-tab">${rows}</table>` +
      (n ? `<div class="se-note ov-look-foot">${n} stored run${n === 1 ? "" : "s"} of this kernel measured another state, ` +
           "or cannot be matched to one. History lists them; they are never shown as this state's result.</div>" : "") +
      `</div>`;
  }
  let NAME = "";                    // the artifact the last run belonged to

  // KSettings "output.afterRun" owns the value and the legacy `op:after` key
  let RUN_AFTER = null; // captured from the toolbar that dispatched this operation
  let AFTER = KSettings.get("output.afterRun");
  if (AFTER_CHOICES.indexOf(AFTER) < 0) AFTER = "target";
  KSettings.on("output.afterRun", (v) => { AFTER = AFTER_CHOICES.indexOf(v) >= 0 ? v : "target"; });
  let RESTING = false, RESTING_KERNEL = null, GPU_UP = null, CPU_ONLY = false;
  const noKernelNow = () => !!(window.KSubject && KSubject.none && KSubject.none());

  document.addEventListener("kscope:pair", onProfilePair);
  document.addEventListener("kscope:pair", onPair);

  const CSS = `
`;
  // Keyboard guard: a repaint that removes the focused control (focus drops to <body>) moves it to a successor
  // (same id, else same kind and data keys, a fold's summary by its fold, else the same place among the shown ones
  // of its kind) or the pane's first control; a focus moved away on
  // purpose is forgotten. Escape in an open fold focuses its summary. `CSS` here is this file's stylesheet.
  function register() {
    const pane = $("outputPane");
    if (!pane || !window.Panes) return;
    guardFocus(pane, () => $("opTab-" + VIEW.TAB));
    // the H5 pane's fallback is a control in its body that shows no help tip, else the body itself, never the grip,
    // the window buttons or refresh, whose tips would cover the open run's line (H5View.openRun rebuilds the body
    // under the focus; a listing that fails leaves no control in it)
    guardFocus($("h5Pane"), () => {
      const h5 = $("h5Pane");
      return h5 ? [...h5.querySelectorAll("#h5Body button, #h5Body select, #h5Body [tabindex='0']")]
        .find((e) => !e.disabled && !e.hasAttribute("data-tip") && e.getClientRects().length) || $("h5Body") : null;
    });
    // an empty timeline's offer names the function on screen; #func fires no change on a switch
    if (document.addEventListener)
      document.addEventListener("kscope:subject", (e) => {
        // first, before any other listener: a look swaps the result slots before anything repaints
        followLook(e && e.detail);
        if (VIEW.KT && !ktimeLive()) paintKtime();
      }, true);
    if (document.addEventListener)
      document.addEventListener("kscope:working", (e) => followWorking(e && e.detail));
    // A capture's offer to capture again repeats that press, so it goes when the kernel, function, look, build or
    // patch changes
    if (document.addEventListener)
      for (const ev of ["kscope:subject", "kscope:working", "sass-history-changed"]) document.addEventListener(ev, dropKeepAll);
    // ...and when a capture setting changes, since the press sends the panel's settings with the old sizing
    for (const k of ["first", "count", "ringBytes", "lanes", "range", "profile", "cta", "warpInCta", "captureMode", "fence"])
      KSettings.on("sasstrace." + k, dropKeepAll);
    // a build's loop ended (livearmed.js loopEnd): its run, if any, has painted
    if (document.addEventListener) document.addEventListener("kscope:loop", () => { settleHeldRun(); settleResults(); });
    if (document.addEventListener) {
      document.addEventListener("kscope:dispatch-settled", settleResults);
      document.addEventListener("kscope:dispatch-finishing", settleResults);
      document.addEventListener("kscope:inline-sass-patching", settleResults);
      document.addEventListener("kscope:source-mapping-ready", settleResults);
    }
    if (!$("opStyle")) {
      const st = document.createElement("style");
      st.id = "opStyle"; st.textContent = CSS;
      document.head.appendChild(st);
    }
    // the pane id stays `output` (saved layouts, URLs); its name is Execution
    Panes.registerPane("output", { title: "Execution", el: pane, weight: 2.4, order: 7,
                                   zone: "bottom", minWidth: 300, defaultVisible: true,
                                   settings: "launch" });
    snapshotResultTemplates();
    Panes.probeOperationPolicy?.();
    mountResultWidgets(selectedResults);
    wireKtimeRowHover(); wireSassTraceRowHover();
    if (VIEW.WF) Panes.onHighlight((p, part, how) => VIEW.WF?.flashPart(p, how));
    // a patch or shard listing numbers other rows: stored headlines repaint with it (pcRefsAsRows)
    window.addEventListener?.("kernelscope:patch-peek", () => { paintKtimeGutter(); paintKtimeRuns(); paintOverview(); });
    for (const ev of ["kernelscope:prepatch-view", "kernelscope:active-sass"])
      window.addEventListener?.(ev, () => { paintKtimeRuns(); paintOverview(); });
    document.addEventListener("kscope:dispatch-settled", (e) => refreshE2eBars(e.detail?.id));
    document.addEventListener("kscope:dispatch-unmarked", (e) => refreshE2eBars(e.detail?.id));
    KSettings.on("sasstrace.format", v => VIEW.ST?.setFormat(v));
    KSettings.on("trace.intFormat", v => VIEW.ST?.setFormat(null, v));
    KSettings.on("trace.jumpSource", v => VIEW.ST?.setJump(v));
    KSettings.on("sasstrace.wide", v => VIEW.ST?.setWide(v));
    KSettings.on("sasstrace.columns", v => VIEW.ST?.setColumns(v));
    // stored headlines name rows by number or pc as this says (pcRefsAsRows)
    KSettings.on("sass.instructionNumbers", () => { paintKtimeRuns(); paintOverview(); });
    for (const key of TIMING.SOL_KEYS)
      KSettings.on("output.sol." + key, () => { paintTiming({settings:true}); paintOverview(); });
    paintProfileTop();
    paintProfileEmpty();
    document.addEventListener("kscope:subject", onProfileSubject);
    // The boundary probe says whether this deployment can profile; repaint only on a changed reason, keeping focus.
    let profNo = profileUnavailable();
    document.addEventListener("kscope:boundary-probe", () => {
      const no = profileUnavailable();
      if (no === profNo) return;
      profNo = no;
      paintProfileTop(); paintProfileEmpty(); syncAutoDl();
    });
    KSettings.on("launch.profileMode", paintProfileTop);
    KSettings.on("launch.profileReport", paintProfileTop);
    // "Auto-download .ncu-rep" holds the report box above and is ticked on the card beside the download
    KSettings.on("launch.profileAutoDownload", () => { paintProfileTop(); syncAutoDl(); });
    KSettings.on("timing.ncuClock", paintProfileTop);
    KSettings.on("timing.ncuCache", paintProfileTop);
    // the Power phases' server bounds (they arrive with the status) repaint the bar too; a stand-in KSettings (the
    // node harnesses') may list no specs
    ["timing.ncuClock", "timing.powerCard", "timing.ledgerCount",
     ...(KSettings.SPECS || []).filter(s => s.phasedKey).map(s => s.id)].forEach(key => KSettings.on(key, () => paintTiming({settings:true})));
    paintTiming();
    KSettings.bind("output.traceWarp", $("edWarp"));
    // the box is 5ch for an index and grows to show a set ("blocks=0,17,40 in_block=0,3") whole
    const fitWarpBox = () => {
      // a pane built without the CUDA trace tab has no box, and a test's stand-in box may hold no text
      const el = $("edWarp"), n = String((el && el.value) || "").length;
      if (el && el.style) el.style.width = n > 3 ? Math.min(n + 3, 40) + "ch" : "";
    };
    const warpBox = $("edWarp");
    if (warpBox && warpBox.addEventListener) ["input", "change"].forEach(ev => warpBox.addEventListener(ev, fitWarpBox));
    KSettings.on("output.traceWarp", fitWarpBox);
    fitWarpBox();
    KSettings.bind("output.traceIters", $("edIters"));
    KSettings.bind("output.traceOps", $("edOps"));
    KSettings.bind("output.traceLines", $("edLines"));
    wireTraceRow($("opLaunchNow"));
    // the tabs repaint their chips on their own clocks: each paint re-checks them against the verdict line
    OV.observeTabProv();
    paintOverview();
    paintResting();
    document.addEventListener("kscope:subject", (e) => {
      const d = e && e.detail;
      if (!d || d.phase === "prepare") return;
      arriveStored(String(d.file || "").replace(/\.json$/, ""), d.func || "");
    });
    document.addEventListener("kscope:nokernel", () => paintOverview());
    // a probe that answered nothing is a dead serve: "no GPU here"
    const peaksKey = st => JSON.stringify(st?.peaks?.rows || [], (_key, value) =>
      value && typeof value === "object" && !Array.isArray(value)
        ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a.localeCompare(b))) : value);
    let lastPeaks = peaksKey(window.Panes?.statusSync?.());
    // Timing controls follow both the phase bounds and the raw-power offer. The first status answer fires no
    // event, so the probe's own answer repaints too, and a later read only when either block changed.
    const timingCapsKey = st => JSON.stringify([st?.phased_timing || null, st?.power_samples || null]);
    let lastTimingCaps = timingCapsKey(window.Panes?.statusSync?.());
    const gpuNow = (st) => {
      GPU_UP = !!(window.Panes && Panes.execAvailable && Panes.execAvailable(st));
      const wasCpu = CPU_ONLY;
      CPU_ONLY = !!(window.Panes && Panes.cpuOnly && Panes.cpuOnly(st));
      if (RESTING) paintResting();
      // the Timing and NCU profile controls come and go with the mode
      if (CPU_ONLY !== wasCpu && typeof paintProfileTop === "function") { paintProfileTop(); paintProfileEmpty(); }
      // status also arrives after stored timings, refreshed in place: compare a snapshot or the SOL controls lose focus.
      const next = peaksKey(st), timingCaps = timingCapsKey(st);
      if (next !== lastPeaks || timingCaps !== lastTimingCaps || CPU_ONLY !== wasCpu) {
        lastPeaks = next; lastTimingCaps = timingCaps;
        paintTiming(); paintOverview();
      }
    };
    document.addEventListener("kscope:status", (e) => gpuNow(e.detail));
    if (window.Panes && Panes.probeStatus) Panes.probeStatus().then(gpuNow);
    wireOptions();
    wireAllOptions();
    selectTab(VIEW.TAB);
    wireExplainedRefusal();
  }


  // The state the part files read as it changes (NAME they also write).
  const live = {
    get NAME() { return NAME; }, set NAME(v) { NAME = v; },
    get LOOKGEN() { return LOOKGEN; },
    get KEEPGEN() { return KEEPGEN; },
    get VERDICT_BUSY() { return OB.isBusy(); },
    get LOOKV() { return LOOKV; },
    get WORKV() { return WORKV; },
    get AFTER() { return AFTER; }, set AFTER(v) { AFTER = v; },
    get RESTING() { return RESTING; }, set RESTING(v) { RESTING = v; },
    get RESTING_KERNEL() { return RESTING_KERNEL; }, set RESTING_KERNEL(v) { RESTING_KERNEL = v; },
    get GPU_UP() { return GPU_UP; }, set GPU_UP(v) { GPU_UP = v; },
    get CPU_ONLY() { return CPU_ONLY; }, set CPU_ONLY(v) { CPU_ONLY = v; },
    get HELD_RUN() { return HELD_RUN; }, set HELD_RUN(v) { HELD_RUN = v; },
    get tabChoice() { return tabChoice; }, set tabChoice(v) { tabChoice = v; },
    get resultTab() { return resultTab; }, set resultTab(v) { resultTab = v; },
    get resultReveal() { return resultReveal; }, set resultReveal(v) { resultReveal = v; },
    get drawnSubject() { return drawnSubject; }, set drawnSubject(v) { drawnSubject = v; },
    get CUR() { return CUR; },
    get VIEW() { return VIEW; },
    get selectedResults() { return selectedResults; },
    get workingResults() { return workingResults; },
    STATEV: () => STATEV(),
    profileOther: () => profileOther(),
    timingOtherWhy: () => timingOtherWhy(),
    ownerOf, captureCurrent, cacheComparison, captureFitsListing,
    reconcileHeld,
  };
  // The part files share this file's helpers and state; rebound when the selected result owner changes.
  function bindParts() {
    const h = { $, AFTER_CHOICES, TABS, RUN_BUILD, LOOK_MATCH, OB, beginRead, cacheComparison, captureCurrent,
        chip, clockChip, comparison, comparisonKey, comparisonOf, confirmH5Store, CUR, defaultLaunchHtml,
        detailsHtml, e2eBarHtml, esc, failWord, finishRead, fmtBytes, fmtDurNs, fmtNum, fmtPctTile,
        fmtStageMs, fmtUs, fnShort, forgetRead, hasProfileFor, insassUnverifiedBadge, keepFocusIn,
        keepH5SaveAnchored, keptCardsHtml, kernelNow, ktimeLead, ktimeLive, ktimeOf,
        ktimeRunsTicket, ktimeRunWhen, runOptionWhen, ktimeScheduleChip, ktimeStaleWhy,
        ktimeWithheld, ktimeWithheldCard, ktimeWithheldCount, ktimeWithheldOf, ktMB, live, loadStoredFor,
        lookFilter, lookMeasured, lookOverviewHtml, lookShort, lookTag, markH5Gone, measured, listFresh, ownRows,
        noKernelNow, noteStaleProfile, otherBuildChip, otherBuildHtml, otherBuildNote, otherVersionOf,
        overviewHtml, overviewMemoryKey, pairBadgeHtml, pairTabBadge, pickerEntries, RUN_VERSIONS,
        ofFunction, ownerOf, paintH5Save, paintKtime, paintKtimeGutter, paintKtimeRuns, paintKtimeVs, paintOverview, paintProfileEmpty,
        paintResting, paintSassTraceSize, paintTabs, paintTiming, paintTraceSize, paintWaveVs,
        pcRefsAsRows, pickTab, plainWords, planChips, post, profBody, profileLive, provChip, provWords,
        recordTiming, resultSubject, resultsHeld, resultVid, reveal, revealResult, runFailWord,
        runNumscope, runPickerHtml, captureFitsListing, sanitizerHtml, sanitizeOfferHtml, sassInsns,
        sassRendered, sassRowIndexOfPc, sasstraceAutoLoad, lightRowSource, selectedResults, selectTab,
        setKtimeRuns, setVerdict, settleHeldRun, settleResults, sideNames, solConfig, solHtml, staleChip, STATEV,
        stdoutHtml, stdoutPairHtml, storedLanded, storedOneLabel, storedOtherVid, storedOtherWhy,
        storedRunLanded, storedRunWords, storedStop, storedSummary, storedTimingLive, storedVerdictLine,
        subjKey, switchBuildHtml, syncHeadUp, syncModeDiffLines, verdictLine, verdictSlot, tabEl, TIMING,
        traceDetailsHtml, traceOtherChip, traceVerdictLine, vidsOf, VIEW, VS_KEY, wantsStored,
        wireH5Fixes, wireRaw, withDefaultLaunchBadge, workingResults, workNow, earlierChip, earlierOf,
        markProfileEarlier, paintProfileRuns, markProfileOther, timingOther, otherOfVid,
        busyTiming, ovFollowVerdict };
    for (const part of [OutputPaneRender, OutputPaneInsass, OutputPaneProfile, OutputPaneKtime,
        OutputPaneTraces, OB, OV]) part.bind(h);
  }
  bindParts();

  window.OutputPane = {
    register, beginCapture, adoptCapture, beginRead, finishRead, forgetRead, retargetRead, selectReadFunction, captureCurrent,
    showRun, showTrace, showTraceResult, showProfile, showError, hasProfileFor, paintH5Save, paintTraceSize, openH5Save,
    paintSassTraceSize, openOptions,
    traceSummaryLine, traceDetailsHtml,
    traceReady: capture => ownerOf(capture)?.view.traceRefresh || Promise.resolve(),
    showStoredTiming, setTimingLoading, storedTimingRun, timingOther, goToHtml, otherOfVid,
    showBusy, clearBusy, busyToken, advanceBusy, busyTiming, selectTab, markStale, runBuilt, releasePendingResult, afterResultsSettled,
    showKtime, ktimeOf, ktimeVerdictLine, paintKtime, setKtimeRuns, ktimeRunsTicket,
    lookRunId, lookOverviewHtml, lookPick,
    lookMeasured, lookTag, refreshStored: () => {
      const S = window.KSubject && KSubject.current ? KSubject.current() : null;
      if (!S || !S.file) return;
      VIEW.STORED.key = "";
      arriveStored(String(S.file).replace(/\.json$/, ""), S.func || "");
    },
    workingState: () => workNow(),
    traceOtherChip, measured, switchBuildHtml,
    ktimeNoLead,
    ktimeRunWhen, runOptionWhen, ktimeShortHead, storedOneLabel, storedVerdictLine,
    showSassTrace, sasstraceOf, sasstraceVerdictLine, setSassTraceRuns,
    ktime: () => ktimeLive(),
    pinKtimePoint,
    ktimeStat, setKtimeStat,
    shardPatchRows, paintKtimeShards, wireKtimeShards,
    ktimeView, selectKtimeView, clearKtimePickError, ktimeWaitsByPc, measuredAtText, measuredAtDoubt,
    paintKtimeGutter,
    ktimeViewSwitchHtml, paintKtimeViewSwitch,
    ktimeMatchesSass, sassRendered: () => { sassRendered(); sasstraceFollowListing(); },
    wireKtimeFollow, ktimeRowHover,
    showInlineSass, clearInlineSass,
    inlineSassHtml, inlineSassVerdict, inlineSassCardHtml, inlineSassStatus,
    insassUnverifiedHtml, scheduleBadge,
    // the aggressive preset's label, chip and rows table: the SASS text edit's apply line reads them too
    insassAggrLabel, insassAggressive, insassAggrChip, insassAggrRowsHtml,
    // the two `*Ms` readers are the one wall rule, so liveedit's strip and the ledger cannot drift into two totals
    insassLedgerHtml, ledgerCardHtml, keptCardsHtml,
    insassCompileMs, insassPatchMs,
    AFTER_CHOICES,
    refreshOverview: paintOverview,
    beginRunNavigation: (value) => {
      const previous = RUN_AFTER;
      RUN_AFTER = AFTER_CHOICES.includes(value) ? value : AFTER;
      return () => { RUN_AFTER = previous; };
    },
    afterRun: () => AFTER,
    setAfterRun: (v) => { if (AFTER_CHOICES.indexOf(v) >= 0) KSettings.set("output.afterRun", v); },
    traceWarp: () => { const w = $("edWarp"); return w ? w.value : String(KSettings.get("output.traceWarp")); },
    // the block trace's loop iterations per point and thread, clamped 1..64
    traceIters: () => +KSettings.get("output.traceIters") || 1,
    traceOps: () => KSettings.get("output.traceOps") !== false,
    loopTruncatedBadge,
    solMetrics, solHtml, stdoutHtml, fmtUs, fmtNum, fmtVal, verdictLine, pickTab,
    // a compare's two sides by the names the verdict gives them (the SASS edit's run line names a reference so too)
    sideNames,
    timingHtml, timingControlsHtml, provenanceHtml,
    sanitizerHtml, sanitizeOfferHtml, looksLikeFault,
    overviewHtml, ncuCardHtml, traceVerdictLine,
    clockChip, serverMsOf, serverTimesHtml, e2eBarHtml,
    current: () => CUR,
    tab: () => VIEW.TAB,
  };
})();
