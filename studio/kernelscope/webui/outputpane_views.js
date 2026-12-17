// Copyright (c) 2026 Aroun Demeure
"use strict";
// Execution pane view painters: tabs, verdict line, resting headline, Overview, run cards,
// H5 buffer slicing, keyboard focus guard, and per-tab advanced options.
(function () {
  let $, TABS, AFTER_CHOICES, RUN_BUILD, LOOK_MATCH, OB,
      confirmH5Store, defaultLaunchHtml, detailsHtml, e2eBarHtml, earlierOf, esc, fmtUs,
      keptCardsHtml, keepH5SaveAnchored, ktimeLive, ktimeStaleWhy, kernelNow, live,
      loadStoredFor, lookFilter, lookMeasured, lookShort, lookTag, markH5Gone,
      noteStaleProfile, noKernelNow, otherBuildChip, otherVersionOf, overviewHtml,
      overviewMemoryKey, paintH5Save, paintKtime, paintKtimeGutter, paintKtimeRuns,
      paintProfileEmpty, paintSassTraceSize, paintTiming, paintTraceSize, pickTab,
      plainWords, profBody, profileLive, recordTiming, resultSubject, resultsHeld,
      resultVid, revealResult, runFailWord, runNumscope, sanitizerHtml, sanitizeOfferHtml,
      sassRendered, sasstraceAutoLoad, settleHeldRun, sideNames, solConfig,
      stdoutHtml, stdoutPairHtml, storedOneLabel, storedOtherVid, storedOtherWhy,
      storedRunLanded, storedSummary, storedTimingLive, storedVerdictLine, subjKey,
      syncModeDiffLines, TIMING, verdictLine, verdictSlot, wireH5Fixes, wireRaw,
      workNow, pairTabBadge, pairBadgeHtml;

  function bind(h) {
    ({ $, TABS, AFTER_CHOICES, RUN_BUILD, LOOK_MATCH, OB,
       confirmH5Store, defaultLaunchHtml, detailsHtml, e2eBarHtml, earlierOf, esc, fmtUs,
       keptCardsHtml, keepH5SaveAnchored, ktimeLive, ktimeStaleWhy, kernelNow, live,
       loadStoredFor, lookFilter, lookMeasured, lookShort, lookTag, markH5Gone,
       noteStaleProfile, noKernelNow, otherBuildChip, otherVersionOf, overviewHtml,
       overviewMemoryKey, paintH5Save, paintKtime, paintKtimeGutter, paintKtimeRuns,
       paintProfileEmpty, paintSassTraceSize, paintTiming, paintTraceSize, pickTab,
       plainWords, profBody, profileLive, recordTiming, resultSubject, resultsHeld,
       resultVid, revealResult, runFailWord, runNumscope, sanitizerHtml, sanitizeOfferHtml,
       sassRendered, sasstraceAutoLoad, settleHeldRun, sideNames, solConfig,
       stdoutHtml, stdoutPairHtml, storedOneLabel, storedOtherVid, storedOtherWhy,
       storedRunLanded, storedSummary, storedTimingLive, storedVerdictLine, subjKey,
       syncModeDiffLines, TIMING, verdictLine, verdictSlot, wireH5Fixes, wireRaw,
       workNow, pairTabBadge, pairBadgeHtml } = h);
  }

  function tabEl(name) {
    const b = $("opBody");
    return b ? b.querySelector(`.op-tab[data-tab="${name}"]`) : null;
  }

  function stdoutText() {
    const CUR = live.CUR;
    if (CUR.stdoutSrc === "trace") {
      const p = CUR.traceRes;
      return (p && p.ok === true && (p.kernels || []).some(k => k.stdout && k.stdout.text)) ? "trace" : "";
    }
    const r = CUR.run;
    if (!r) return "";
    const compare = r.mode === "compare" || (r.original && r.patched);
    const texts = compare
      ? [((r.patched || {}).stdout || {}).text, ((r.original || {}).stdout || {}).text]
      : [(r.stdout || {}).text];
    return texts.filter(t => t).map(String).join("\n");
  }

  function tabHas(name) {
    const CUR = live.CUR, VIEW = live.VIEW;
    if (name === "launch" || name === "overview") return true;
    if (name === "waveform") {
      const t = traceShown();
      return !!(t && t.trace) || !!(t && (t.opts || {}).note);
    }
    if (name === "profile") return !!profileLive();
    if (name === "h5") return !!(CUR.run && CUR.run.h5_path);
    if (name === "timing" && storedTimingLive()) return true;
    if ((name === "ktime" || name === "sasstrace") && (VIEW.STORED[name] || storedSummary()[name])) return true;
    if (name === "timing") return !!CUR.run;
    if (name === "ktime" && VIEW.kruns.rows.length > 0) return true;
    if (name === "ktime") return !!ktimeLive();
    if (name === "sasstrace") return !!(CUR.sasstrace && CUR.sasstrace.doc);
    if (name === "stdout") return !!stdoutText();
    if (name === "details") return !!tabEl("details")?.firstChild;
    return true;
  }

  const LOOK_TAB_KIND = { ktime: "ktime", profile: "profile", sasstrace: "sasstrace", waveform: null };

  function lookPick(kind) {
    const CUR = live.CUR, VIEW = live.VIEW, v = live.STATEV();
    if (!v || VIEW.STORED.look !== v || !VIEW.STORED.lookRows) return null;
    const rows = VIEW.STORED.lookRows[kind] || [];
    const on = kind === "ktime" ? (CUR.ktime && (CUR.ktimeCtx || {}).run_id)
      : kind === "sasstrace" ? (CUR.sasstrace && CUR.sasstrace.doc && CUR.sasstrace.run_id)
      : kind === "profile" ? (CUR.profile && CUR.profile.run_id) : null;
    return (on && rows.find((r) => r && r.run_id === on)) || rows[0] || null;
  }

  function freshOn(t) {
    const CUR = live.CUR;
    if (t === "ktime") return !!(CUR.ktime && !(CUR.ktimeCtx || {}).stored);
    if (t === "profile") return !!(CUR.profile && !CUR.profile.stored);
    if (t === "sasstrace") return !!(CUR.sasstrace && CUR.sasstrace.doc && !(CUR.sasstrace.ctx || {}).stored);
    if (t === "waveform") return !!CUR.trace;
    return false;
  }

  function lookTabMark(t) {
    const CUR = live.CUR, VIEW = live.VIEW, LOOKV = live.LOOKV;
    if (!LOOKV && !live.STATEV() && VIEW.STORED.unknown && (t in LOOK_TAB_KIND) && tabHas(t) && !freshOn(t))
      return { kind: "unknown", why: "state unknown: which state of this kernel this result measured is not known yet" };
    const v = live.STATEV();
    const st = VIEW.STORED, prev = !st.landed && st.prev && st.prev.key === st.key ? st.prev.lookTop : null;
    if (!v || !(t in LOOK_TAB_KIND) || st.look !== v || !(st.lookTop || prev)) return null;
    if (!LOOKV && (freshOn(t) || !LOOK_TAB_KIND[t])) return null;
    const k = LOOK_TAB_KIND[t];
    const r = !k ? null : st.lookTop ? lookPick(k)
      : prev[k] && prev[k].state_match === "other_build" ? prev[k] : null;
    if (VIEW.STORED.lookNoServe || !r) return null;
    if (r.state_match === "other_build") {
      const s = t === "sasstrace" && CUR.sasstrace;
      if (s && s.doc && live.captureFitsListing(s.doc.sass_identity, s.cubin_sha256) === true) return null;
      return { kind: "other", why: `A recording of another build than ${lookShort(v)}, so its numbers describe that build` };
    }
    const m = r.state_match === "exact" ? "exact" : "probable";
    return { kind: m, why: m + ": " + LOOK_MATCH[m] };
  }

  function lookMissTip(t) {
    const VIEW = live.VIEW, LOOKV = live.LOOKV, v = live.STATEV();
    if (!v || !(t in LOOK_TAB_KIND) || VIEW.STORED.look !== v || !VIEW.STORED.lookTop || VIEW.STORED.lookNoServe) return "";
    if (!LOOKV && (freshOn(t) || !LOOK_TAB_KIND[t])) return "";
    const k = LOOK_TAB_KIND[t];
    if (k && lookPick(k)) return "";
    return LOOKV ? `not measured at ${lookShort(LOOKV)}` : `no run yet for the working state ${lookShort(v)}`;
  }

  function staleChip(face, why) {
    return `<span class="seeded-chip seeded-warn op-stalechip" title="${esc(why || "")}" data-tip="help">` +
      `&#9888; ${esc(face)}</span>`;
  }

  function staleOf(t) {
    const CUR = live.CUR;
    if (t === "waveform" && CUR.trace && (CUR.traceStaleWhy || (CUR.trace.held && CUR.trace.held.why)))
      return CUR.traceStaleWhy || CUR.trace.held.why;
    if (t === "timing" && live.timingOtherWhy()) return live.timingOtherWhy();
    if (RUN_TABS.has(t) && CUR.run && earlierOf(CUR.run)) return earlierOf(CUR.run);
    if (t === "ktime" && ktimeLive() && ktimeStaleWhy()) return ktimeStaleWhy();
    if (t === "sasstrace" && CUR.sasstrace?.ctx?.stale) return CUR.sasstrace.ctx.stale;
    if (t === "profile" && live.profileOther()) return live.profileOther();
    if (t === "profile" && CUR.profile && CUR.profileStaleWhy) return CUR.profileStaleWhy;
    if (t === "profile" && CUR.profile && earlierOf(CUR.profile)) return earlierOf(CUR.profile);
    const m = lookTabMark(t);
    return m && m.kind === "other" ? m.why : "";
  }

  function setTimelineOnly(on) {
    const tab = tabEl("ktime");
    if (on != null) tab?.classList.toggle("op-kt-tlonly", on);
    $("outputPane")?.classList.toggle("op-tlonly", live.VIEW.TAB === "ktime" && !!tab?.classList.contains("op-kt-tlonly"));
  }

  function paintTabs() {
    const el = $("opTabs");
    if (!el) return;
    const CUR = live.CUR, VIEW = live.VIEW;
    const pane = $("outputPane");
    const storedRun = !CUR.run && !!(VIEW.STORED.run || storedTimingLive());
    if (pane) pane.classList.toggle("op-stored-run", storedRun);
    const tabs = TABS.filter(t => t !== "h5");
    const focused = el.contains(document.activeElement) ? document.activeElement.dataset.tab : null;
    const more = $("opTabMore"), moreFocused = !!more && more === document.activeElement;
    el.innerHTML = '<span class="op-tablist" role="tablist" aria-label="Execution">' + tabs.map(t => {
      const has = tabHas(t);
      const label = UICaps.outputLabel(t);
      const tip0 = t === "launch" ? "The launch plan: grid, block, inputs and expected outputs"
        : t === "overview" ? "Run, perf, trace or profile, and the results"
        : t === "sweep" ? "Run the plan's points in one request and compare them with another build"
        : t === "compiler" ? ""
        : t === "stdout" && !has ? (storedRun ? "A stored run keeps no printf output" : "Nothing printed yet")
        : t === "details" && !has ? (storedRun ? "A stored run keeps no logs" : "No logs yet")
        : has ? "" : "Nothing open here yet";
      const miss = lookMissTip(t), stale = staleOf(t), mark = stale ? null : lookTabMark(t);
      const tip = [tip0, miss, stale, mark ? mark.why : ""].filter(Boolean).map(esc).join(" · ");
      const help = has && !miss && !stale && !mark;
      return `<button type="button" class="op-tabbtn op-tab-${t}${VIEW.TAB === t ? " op-on" : ""}${has ? "" : " op-empty"}${miss ? " op-lookmiss" : ""}${stale ? " op-tab-stale" : ""}${mark && mark.kind !== "exact" ? " op-tab-" + mark.kind : ""}" ` +
        `id="opTab-${t}" role="tab" aria-selected="${VIEW.TAB === t}" aria-controls="opPanel-${t}" ` +
        `tabindex="${VIEW.TAB === t ? 0 : -1}" data-tab="${t}"${tip ? ` title="${tip}"${help ? ' data-tip="help"' : ""}` : ""}>${label}${pairTabBadge(t)}${pairBadgeHtml(t)}</button>`;
    }).join("") + `</span><button type="button" class="op-tabbtn op-tab-h5" id="opTab-h5" data-tab="h5" aria-controls="h5Pane"
      title="${tabHas("h5") ? esc("Open this run's H5 (" + String(CUR.run.h5_path || CUR.run.run_id).split("/").pop().replace(/\.h5$/, "") + ") in the H5 Explorer") : "Open the H5 Explorer: this kernel's runs, newest first"}" data-tip="help">H5</button>`;
    el.querySelectorAll(".op-tabbtn").forEach(b => {
      b.onclick = () => selectTab(b.dataset.tab);
      b.onfocus = () => b.scrollIntoView({ block: "nearest", inline: "nearest" });
    });
    el.onkeydown = event => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      const current = tabs.indexOf(event.target.dataset.tab);
      if (current < 0) return;
      event.preventDefault();
      const index = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1
        : (current + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
      selectTab(tabs[index]);
      $("opTab-" + tabs[index])?.focus();
    };
    if (focused) $("opTab-" + focused)?.focus();
    if (more) { el.appendChild(more); if (moreFocused) more.focus({ preventScroll: true }); }
    const body = $("opBody");
    if (body) body.querySelectorAll(".op-tab").forEach(d => {
      d.id = "opPanel-" + d.dataset.tab;
      d.setAttribute("role", "tabpanel");
      d.setAttribute("aria-labelledby", "opTab-" + d.dataset.tab);
      d.style.display = (d.dataset.tab === VIEW.TAB) ? "" : "none";
      d.classList.toggle("op-stale-edge", !!staleOf(d.dataset.tab));
    });
    setTimelineOnly();
  }

  function selectTab(name) {
    const CUR = live.CUR, VIEW = live.VIEW;
    if (name === "values") name = "overview";
    if (name === "plan") name = "launch";
    if (name === "h5") {
      openRunH5();
      name = "overview";
    }
    if (TABS.indexOf(name) < 0) return;
    live.resultTab = null;
    live.tabChoice++;
    const ae = document.activeElement, body0 = $("opBody");
    const fromPanel = !!(ae && body0 && (body0.contains(ae) || $("ovHeadUp")?.contains(ae))
      && !(ae.closest && ae.closest(`.op-tab[data-tab="${name}"]`)));
    VIEW.TAB = name;
    if (name === "waveform") paintTraceSize();
    if (name === "sasstrace") paintSassTraceSize();
    syncHeadUp();
    const action = $("opLaunchNow"), actions = $("opActions");
    const verb = { ktime: "ktime", waveform: "trace", sasstrace: "sass_trace" }[name];
    if (actions) {
      actions.hidden = !verb;
      if (verb) tabEl(name)?.querySelector(".op-sect-head")?.prepend(actions);
    }
    if (action && verb) {
      action.dataset.launchVerb = verb;
      action.dataset.launchLabel = {
        overview: CUR.run ? "Run again" : "Run", waveform: "Capture CUDA trace",
        ktime: "Capture Warp timeline", sasstrace: "Capture SASS trace",
      }[name];
      if (window.LaunchPanel?.paintTabActions) LaunchPanel.paintTabActions();
    }
    paintTabs();
    if (window.Panes && Panes.flushShown) Panes.flushShown();
    for (const t of Object.keys(ADV)) if (t === name || ADV[t].after() === action) paintOptions(t);
    if (fromPanel && document.activeElement === ae && (!ae.isConnected || !ae.getClientRects().length))
      $("opTab-" + name)?.focus({ preventScroll: true });
    try { document.dispatchEvent(new CustomEvent("kscope:output-tab", { detail: { tab: name } })); } catch (e) {}
    if (name === "waveform" && VIEW.WF) { try { VIEW.WF.render && VIEW.WF.render(); } catch (e) {} }
    if (name === "sasstrace" && VIEW.ST) {
      try { VIEW.ST.render(); } catch (e) {}
      try {
        if (window.SassEdit && SassEdit.refreshSassTraceRuns && !VIEW.STRUNS_FRESH)
          SassEdit.refreshSassTraceRuns();
      } catch (e) {}
      VIEW.STRUNS_FRESH = false;
    }
    if (name === "sasstrace") sasstraceAutoLoad();
    if (name === "ktime" && VIEW.KT) {
      try { if (!VIEW.KT.needsRender || VIEW.KT.needsRender()) VIEW.KT.render(); } catch (e) {}
      const fresh = VIEW.kruns.fresh != null && VIEW.kruns.fresh === CUR.ktimeKey;
      VIEW.kruns.fresh = null;
      try {
        if (!fresh && window.SassEdit && SassEdit.refreshKtimeRuns) SassEdit.refreshKtimeRuns();
      } catch (e) {}
    }
    if (name === "ktime") loadStoredFor("ktime");
    if (name === "profile") {
      try {
        if (window.SassEdit && SassEdit.loadStoredProfile) SassEdit.loadStoredProfile();
      } catch (e) {}
    }
  }

  function hasProfileFor(name, fn) {
    const CUR = live.CUR;
    return !!CUR.profile && CUR.profile.ok === true
      && CUR.profileKey === subjKey(name, fn) && profileLive() === CUR.profile;
  }

  function openRunH5() {
    const r = live.CUR.run;
    if (!window.H5View) return;
    const pressed = document.activeElement?.id === "opTab-h5";
    if (r && r.h5_path) (H5View.openRun || H5View.open)(r.h5_path);
    else Panes.setPaneVisible("h5", true);
    const lay = Panes.layout ? Panes.layout() : null;
    if (lay && lay.focused && lay.focused !== "h5" && Panes.focusPane) Panes.focusPane("h5");
    const ae = document.activeElement;
    if (pressed) {
      const go = () => {
        const now = document.activeElement;
        if (now !== ae && now && now !== document.body) return;
        const h5 = $("h5Pane");
        const to = h5 && [...h5.querySelectorAll(".h5-openlatest, button, select, [tabindex='0']")]
          .find((e) => !e.disabled && e.getClientRects().length && !e.closest(".pane-header, .pane-winbtns"));
        if (to) to.focus({ preventScroll: true });
      };
      requestAnimationFrame(() => requestAnimationFrame(go));
    }
  }

  function recordedShown() {
    const t = traceSummary(), k = ktimeLive(), p = profileLive();
    return !!(live.CUR.storedTiming || (t && t.seeded) || (k && k.seeded) || (p && p.seeded));
  }

  function restingHtml() {
    if (noKernelNow()) return "";
    if (recordedShown())
      return '<span class="se-note">' + (live.CPU_ONLY ? "Recorded results"
        : live.GPU_UP === false ? "no GPU here — showing recorded results"
        : "showing recorded results — run to measure here") + "</span>";
    if (storedReading()) return "";
    return '<span class="se-note">no result yet</span>';
  }

  function storedReading() {
    const VIEW = live.VIEW;
    return !noKernelNow() && (!VIEW.STORED.key || (!VIEW.STORED.landed && !VIEW.STORED.settled));
  }

  function paintResting() {
    const s = storedSummary();
    const line = storedVerdictLine(s, storedOtherWhy(s), storedOtherVid(s));
    if (!line && live.RESTING === live.selectedResults && live.RESTING_KERNEL === kernelNow() &&
        live.selectedResults.verdict?.kind === "idle" && storedReading() && !recordedShown()) return;
    setVerdict(line || restingHtml(), line ? "stored" : "idle");
    live.RESTING = live.selectedResults;
    live.RESTING_KERNEL = kernelNow();
  }

  const busyTiming = () => OB.isBusy() && !!(window.LaunchPanel && LaunchPanel.busyInfo &&
    (LaunchPanel.busyInfo() || {}).verb === "time");

  function setVerdict(html, kind, source) {
    const CUR = live.CUR, VIEW = live.VIEW, selectedResults = live.selectedResults;
    const slot = (kind || "result") === "result" && source !== "progress" ? verdictSlot(source) : null;
    const why = (slot === "run" || slot === "profile") && earlierOf(CUR[slot]);
    const other = slot === "ktime" && otherVersionOf("ktime", CUR.ktimeRun);
    selectedResults.verdict = {
      html: html || "", kind: kind || "result", source, key: VIEW.STORED.key,
      marked: !!(why || other),
    };
    live.RESTING = false;
    const wasBusy = OB.isBusy();
    OB.setVerdictBusy(false);
    if (wasBusy && window.KBusy) {
      if (window.LaunchPanel && LaunchPanel.isBusy && LaunchPanel.isBusy()) KBusy.update("exec", { op: OB.busyOp() });
      else KBusy.end("exec");
    }
    if (selectedResults.verdict.kind === "result") VIEW.AWAY.delete(VIEW.STORED.key);
    if (wasBusy && paintTiming() !== false) OB.setBusyTimingPainted(busyTiming());
    if (resultsHeld() && source !== "progress" && source !== "inlineSassError") {
      const queued = source === "inlineSass" && window.LaunchPanel?.busyInfo?.()?.press &&
        !live.workingResults.pending.has("run");
      if (queued) OB.setVerdictBusy(wasBusy);
      else $("opVerdict")?.querySelectorAll("a.lx-cancel, a.ed-cancel").forEach(a => {
        const disabled = document.createElement("span");
        disabled.className = "ed-cancel";
        disabled.setAttribute("aria-disabled", "true");
        disabled.textContent = "cancel";
        a.replaceWith(disabled);
      });
      syncHeadUp();
      return;
    }
    const v = $("opVerdict");
    if (!v) return;
    if (wasBusy && live.LOOKV) {
      const link = v.querySelector(".op-busy-cancel a.ed-cancel");
      OB.setBusyAway(link && OB.busyKey() ? { link, press: OB.busyKey() } : null);
    }
    v.innerHTML = (html || "") + (why ? " " + earlierChip(why) : "");
    const kindBadge = other && v.querySelector(".badge.ok");
    if (kindBadge) kindBadge.insertAdjacentHTML("afterend", otherBuildChip(other));
    v.querySelectorAll(".bp-clock[data-e2e-clock]").forEach(el => {
      const current = window.BuildProfile?.clockHtml?.(Number(el.dataset.e2eClock), el.dataset.e2eKind,
        { pending: el.dataset.e2ePending !== "false" });
      if (current) el.outerHTML = current;
    });
    v.querySelectorAll("a.op-chip").forEach(a => {
      a.onclick = (ev) => { ev.preventDefault(); selectTab(a.dataset.tab); };
    });
    holdVerdictCore(v);
    paintKtimeRuns();
    ovFollowVerdict();
    syncHeadUp();
  }

  const HEADUP_SOURCES = new Set([undefined, "trace", "profile", "ktime", "sasstrace"]);

  function headUpLine() {
    const v = live.selectedResults.verdict || {};
    if (live.VIEW.TAB !== "overview" || OB.isBusy()) return false;
    if (v.kind === "idle" || v.kind === "stored") return true;
    if (v.kind !== "result" || !HEADUP_SOURCES.has(v.source)) return false;
    const cap = v.source ? live.CUR[verdictSlot(v.source)] : null;
    const ok = cap && (cap.ok !== undefined ? cap.ok : cap.doc ? cap.doc.ok : undefined);
    return ok !== false;
  }

  const runHeadNow = () => !!(live.CUR.run && live.CUR.run.ok === true && !(live.CUR.runCtx || {}).invalidated);

  function syncHeadUp() {
    const pane = $("outputPane"), up = $("ovHeadUp");
    if (!pane || !up) return;
    const head = $("ovBody")?.querySelector(".ov-result > .ov-head");
    if (!head) { up.replaceChildren(); delete up.dataset.html; }
    else if (up.dataset.html !== head.innerHTML || !up.firstElementChild) {
      up.dataset.html = head.innerHTML;
      const copy = head.cloneNode(true), last = document.createElement("span");
      last.className = "ov-lastrun"; last.textContent = "last run";
      copy.prepend(last);
      const vd = copy.querySelector(".ov-verdict");
      if (vd && !vd.title) vd.title = vd.textContent.trim();
      up.replaceChildren(copy);
      wireOverviewLinks(up);
    }
    pane.classList.toggle("ov-hashead", !!head && live.VIEW.TAB === "overview");
    pane.classList.toggle("ov-headup", !!head && headUpLine());
  }

  let VCORE_RO = null;
  function holdVerdictCore(v) {
    if (VCORE_RO) VCORE_RO.disconnect();
    const core = v.querySelector(":scope > .op-vcore");
    if (!core) { v.style.removeProperty("--op-vcore"); return; }
    const put = () => { if (core.scrollWidth) v.style.setProperty("--op-vcore", core.scrollWidth + "px"); };
    if (window.ResizeObserver) {
      VCORE_RO = VCORE_RO || new ResizeObserver((es) => es.forEach((e) => {
        const p = e.target.parentElement;
        if (p && e.target.scrollWidth) p.style.setProperty("--op-vcore", e.target.scrollWidth + "px");
      }));
      VCORE_RO.observe(core);
    }
    put();
  }

  const RUN_TABS = new Set(["timing", "stdout", "details"]);

  function runBuilt(runId, vid, why) {
    if (!runId) return;
    RUN_BUILD.delete(runId);
    RUN_BUILD.set(runId, { vid: vid || null, why: why || null });
    if (RUN_BUILD.size > 32) RUN_BUILD.delete(RUN_BUILD.keys().next().value);
    const W = live.workingResults.slots;
    const onRun = !!(W.run && W.run.run_id === runId), onProfile = !!(W.profile && W.profile.run_id === runId);
    if (!why || live.CUR !== W || !(onRun || onProfile)) return;
    const sv = live.selectedResults.verdict || {};
    if (sv.kind === "result" && !OB.isBusy() && W[verdictSlot(sv.source)]?.run_id === runId)
      setVerdict(sv.html, "result", sv.source);
    if (onProfile) markProfileEarlier();
    paintOverview();
  }

  const earlierChip = (why) => staleChip("earlier build", why).replace("op-stalechip", "op-stalechip op-earlier");

  function markProfileEarlier() {
    const why = earlierOf(live.CUR.profile), pt = profBody();
    const at = pt && (pt.querySelector(".se-ncu-card > .se-runtitle") || pt);
    if (why && at && !at.querySelector(".op-earlier")) at.insertAdjacentHTML("afterbegin", earlierChip(why) + " ");
    paintTabs();
  }

  function markStale(why) {
    const CUR = live.CUR;
    let changed = false;
    if (CUR.ktime && !CUR.ktimeStale) {
      CUR.ktimeStale = why || "the build changed";
      paintKtime();
      changed = true;
    }
    const v = CUR.run ? $("opVerdict") : null;
    if (v && !v.querySelector(".op-stale")) {
      v.insertAdjacentHTML("beforeend",
        ` <span class="op-stale" title="${esc(why || "")}">&#9888; other build</span>`);
      changed = true;
    }
    if (changed) paintOverview();
  }

  function reveal() {
    if (resultsHeld()) { live.resultReveal = resultSubject(); return; }
    if (window.Panes && Panes.setPaneVisible) Panes.setPaneVisible("output", true);
  }

  function traceShown() { return live.CUR.trace && (live.CUR.trace.held ? live.CUR.trace.held.t : live.CUR.trace); }

  function traceSummary() {
    const t = traceShown();
    if (!t) return null;
    const o = t.opts || {};
    const loading = !!o.loading && !o.noCatalog;
    if (!t.trace) return (loading || o.stale || o.error || o.otherBuild)
      ? { loading, stale: !!o.stale, error: o.error || null, otherBuild: o.otherBuild || null } : null;
    const recs = (t.trace.records || []).length;
    const warps = [...new Set((t.trace.records || []).map(r => r && r.warp).filter(w => w != null))];
    const sel = (t.trace.warp && t.trace.warp.selected != null) ? t.trace.warp.selected : (warps.length ? warps[0] : null);
    const tot = (t.trace.warp && t.trace.warp.total != null) ? t.trace.warp.total : (warps.length > 1 ? warps.length : null);
    const seeded = typeof SeededChip !== "undefined"
      ? SeededChip.of(t.tdiff, t.trace, t.tdiff && t.tdiff.a_trace, t.tdiff && t.tdiff.b_trace)
      : (t.tdiff && t.tdiff.seeded) || t.trace.seeded || null;
    const pv = o.provenance;
    const prov = pv && !pv.fresh && (pv.seeded || pv.created_at) ? pv : null;
    const other = pv && pv.other_build ? pv : null;
    const tw = t.trace.warps;
    const set = !tw ? null : tw.smids ? (tw.traced != null ? tw.traced : tw.count) : tw.count > 1 ? tw.count : null;
    return { records: recs, warp: sel, warps: tot, set, stale: !!o.stale, seeded, prov, other };
  }

  function verdictProvNow() {
    return live.selectedResults.verdict?.kind === "result" || OB.isBusy() ? null : storedOneLabel(storedSummary());
  }

  function ovFollowVerdict() {
    if (verdictProvNow() !== live.VIEW.OV_VPROV) paintOverview();
    syncTabProv();
  }

  const TAB_PROV = "#ktSeeded .seeded-chip, #stMeta .seeded-chip, #waveSeeded .seeded-chip, " +
    "#opProfBody .ncu-stored .seeded-chip, #opBody .tm-stored .seeded-chip";
  let TABPROV_MO = null, TABPROV_SAID, TABPROV_OWED = true;

  function syncTabProv() {
    syncModeDiffLines();
    if (resultsHeld()) return;
    const said = verdictProvNow();
    if (TABPROV_MO && TABPROV_MO.takeRecords().length) TABPROV_OWED = true;
    if (TABPROV_MO && !TABPROV_OWED && said === TABPROV_SAID) return;
    TABPROV_OWED = false;
    TABPROV_SAID = said;
    const body = $("opBody") || document;
    body.querySelectorAll(TAB_PROV).forEach((c) => {
      const same = !!said && !c.classList.contains("op-stalechip") && !c.classList.contains("seeded-warn")
        && c.textContent === said;
      if (c.classList.contains("op-said") !== same) c.classList.toggle("op-said", same);
    });
    body.querySelectorAll("#opBody [data-said]").forEach((e) => {
      const same = !!said && e.dataset.said === said;
      if (e.classList.contains("op-said") !== same) e.classList.toggle("op-said", same);
    });
  }

  function observeTabProv() {
    if (window.MutationObserver && $("opBody")) {
      TABPROV_MO = new MutationObserver(() => { TABPROV_OWED = true; syncTabProv(); });
      TABPROV_MO.observe($("opBody"), { childList: true, subtree: true });
    }
  }

  let OV_EMPTY_SAID = null;

  function paintOverview() {
    if (resultsHeld()) return;
    const CUR = live.CUR, VIEW = live.VIEW, LOOKV = live.LOOKV;
    live.drawnSubject = resultSubject();
    const tab = tabEl("overview");
    if (!tab) return;
    const el = $("ovBody") || tab;
    const ae = document.activeElement;
    const focusTab = ae && el.contains(ae) && ae.matches && ae.matches(".ov-card[data-tab]") ? ae.dataset.tab : null;
    const stateNone = !LOOKV && workNow() && VIEW.STORED.look === live.WORKV && VIEW.STORED.landed && !CUR.run &&
      !CUR.error && !profileLive() && !ktimeLive() && !(CUR.sasstrace && CUR.sasstrace.doc) &&
      !Object.keys(storedSummary()).length && !noKernelNow();
    const chip0 = $("ovSave")?.querySelector(".h5s-chip");
    const reading = storedReading() || (!LOOKV && !!workNow() && VIEW.STORED.landed && VIEW.STORED.look !== live.WORKV);
    const keep = reading && OV_EMPTY_SAID?.kernel === overviewMemoryKey() ? OV_EMPTY_SAID.line : null;
    el.innerHTML = overviewHtml({
      stateNone, elsewhere: !!VIEW.STORED.elsewhere, reading, keep,
      sol: solConfig(), run: CUR.run, runCtx: CUR.runCtx, runEarlier: earlierOf(CUR.run),
      trace: traceSummary(),
      traceRes: CUR.traceRes, profile: profileLive(), profileOther: live.profileOther(),
      blockCheck: CUR.traceRes && CUR.run && CUR.run.run_id &&
        CUR.traceResRun === CUR.run.run_id ? CUR.traceRes : null,
      ktime: ktimeLive(), ktimeStale: ktimeStaleWhy(),
      ktimeOther: !!otherVersionOf("ktime", CUR.ktimeRun), error: CUR.error,
      storedTiming: storedTimingLive(), timingOther: live.timingOtherWhy(), noKernel: noKernelNow(),
      look: LOOKV ? {
        vid: LOOKV, rows: VIEW.STORED.look === LOOKV ? VIEW.STORED.lookTop : null,
        pending: VIEW.STORED.look !== LOOKV || !VIEW.STORED.lookTop,
        startedAt: VIEW.STORED.startedAt, noServe: VIEW.STORED.look === LOOKV && !!VIEW.STORED.lookNoServe,
        unmatched: VIEW.STORED.look === LOOKV ? VIEW.STORED.lookUnmatched : 0,
      } : null,
      stored: storedSummary(),
      verdictProv: (VIEW.OV_VPROV = verdictProvNow()) && !runHeadNow() ? VIEW.OV_VPROV : null,
      ktimeProv: (CUR.ktimeCtx || {}).stored ? CUR.ktimeCtx : null,
      ktimeBytes: (CUR.ktimeCtx || {}).receivedBytes,
      sasstrace: CUR.sasstrace && CUR.sasstrace.doc
        ? {
          summary: CUR.sasstrace.doc.summary || {}, stopped: CUR.sasstrace.doc.stopped || null,
          fn: (CUR.sasstrace.ctx || {}).fn || CUR.sasstrace.doc.function || "",
          prov: (CUR.sasstrace.ctx || {}).stored ? CUR.sasstrace.ctx : null,
          stale: (CUR.sasstrace.ctx || {}).stale || null,
          other: !!otherVersionOf("sasstrace", CUR.sasstrace.run_id),
          doc: CUR.sasstrace.doc,
        } : null,
    });
    if (!reading && !traceSummary()?.loading) {
      const line = el.querySelector(":scope > .ov-empty-line");
      OV_EMPTY_SAID = line ? { kernel: overviewMemoryKey(), line: line.outerHTML } : null;
    }
    if (CUR.runCtx?.resultClock != null && !CUR.runCtx.resultMarked) {
      CUR.runCtx.resultMarked = true;
      window.BuildProfile?.mark?.("result", undefined, CUR.runCtx.resultClock);
    }
    el.querySelectorAll('.ov-card[data-tab][role="button"]').forEach(card => {
      card.onclick = (ev) => {
        const ctl = ev.target.closest ? ev.target.closest("button, a, select, input, label") : null;
        if (ctl && ctl !== card && card.contains(ctl)) return;
        selectTab(card.dataset.tab);
      };
      card.onkeydown = (ev) => {
        if (ev.target !== card || (ev.key !== "Enter" && ev.key !== " ")) return;
        ev.preventDefault();
        selectTab(card.dataset.tab);
      };
    });
    if (focusTab) {
      const again = el.querySelector(`.ov-card[data-tab="${focusTab}"][role="button"]`);
      if (again) again.focus({ preventScroll: true });
    }
    if (CUR.run && CUR.run.ok === true && !(CUR.runCtx || {}).invalidated)
      wireValues(el, CUR.run, (CUR.runCtx || {}).fn || CUR.run.function || "");
    if (!LOOKV && !workNow() && VIEW.STORED.unknown && Object.keys(storedSummary()).length)
      el.insertAdjacentHTML("afterbegin", `<div class="se-note ov-state-none">Stored results: build unknown; may belong to another state.</div>`);
    const host = $("ovSave");
    if (chip0 && host && !host.firstElementChild) { host.appendChild(chip0); host.hidden = false; }
    wireOverviewLinks(el);
    syncHeadUp();
    paintH5Save();
    keepH5SaveAnchored();
    paintTabs();
    if (live.RESTING) paintResting();
  }

  function wireOverviewLinks(el) {
    el.querySelectorAll("a[data-ovtab], a.op-chip[data-tab], a.op-tol-link[data-tab]").forEach(a => {
      a.onclick = (ev) => { ev.preventDefault(); selectTab(a.dataset.ovtab || a.dataset.tab); };
    });
    const OPEN = window.OutputPaneRender && OutputPaneRender.ovOpen, MORE = window.OutputPaneRender && OutputPaneRender.ovMore,
      DETAIL = window.OutputPaneRender && OutputPaneRender.ovDetail, FILE = window.OutputPaneRender && OutputPaneRender.ovFile;
    el.querySelectorAll("button.ov-more").forEach(b => {
      b.onclick = () => {
        const key = b.dataset.more, end = !!b.dataset.end;
        if (!MORE || !key) return;
        const build = DETAIL && DETAIL(key), read = build && build.read, f = FILE && FILE.get(key);
        const kept = OutputPaneRender.ovReplyKept(read, f);
        if (read && f && (f.wait || (f.gone && !kept))) return;
        if (!MORE.has(key) && read && FILE && !(f && f.b) && !kept) {
          readH5More(key, read);
          return;
        }
        if (MORE.has(key)) MORE.delete(key); else MORE.add(key);
        const box = b.closest(".ov-detail");
        if (box && build) { box.innerHTML = build(); wireOverviewLinks(box); } else paintOverview();
        const top = [...document.querySelectorAll("#ovBody button.ov-more")].find(x => x.dataset.more === key && !x.dataset.end);
        if (top) { top.focus({ preventScroll: true }); if (end) top.scrollIntoView({ block: "nearest" }); }
      };
    });
    el.querySelectorAll("tr.ov-bufrow.ov-canopen").forEach(tr => {
      const det = tr.nextElementSibling;
      if (!det || !det.classList.contains("ov-bufdet")) return;
      const toggle = () => {
        const open = det.hidden;
        det.hidden = !open;
        tr.setAttribute("aria-expanded", String(open));
        if (OPEN) OPEN.set(tr.dataset.okey || tr.dataset.buf, open);
      };
      tr.onclick = (ev) => {
        const sel = window.getSelection && getSelection();
        if (ev.target.closest("a, button") || (sel && !sel.isCollapsed && tr.contains(sel.anchorNode))) return;
        toggle();
      };
      tr.onkeydown = (ev) => {
        if (ev.target !== tr || (ev.key !== "Enter" && ev.key !== " ")) return;
        ev.preventDefault();
        toggle();
      };
    });
  }

  async function readH5More(key, read) {
    const MORE = OutputPaneRender.ovMore, FILE = OutputPaneRender.ovFile, DETAIL = OutputPaneRender.ovDetail;
    FILE.delete(key);
    FILE.set(key, { wait: true, at: performance.now() });
    while (FILE.size > 64) FILE.delete(FILE.keys().next().value);
    redrawDetail(key, DETAIL);
    let got;
    try { got = await sliceH5More(read); } catch (e) { got = { failed: true, why: String((e && e.message) || e) }; }
    if (got.b || read.exact) MORE.add(key);
    FILE.set(key, got);
    redrawDetail(key, DETAIL);
    if (got.gone) markH5Gone(read.path);
  }

  async function sliceH5More(read) {
    const postReq = async (op, body) => {
      const t = await Panes.httpPost("api/" + op, body);
      if (t && t.sent && t.status === 404) return { gone: true };
      const p = t && t.json;
      return p && p.ok === true ? p : { failed: true, why: (p && p.error) || (t && t.sent ? "HTTP " + t.status : "the serve did not answer") };
    };
    const meta = await postReq("h5_meta", { path: read.path, fetch: false });
    if (!meta.ok) return meta;
    const ds = (role) => (meta.datasets || []).find(d => d && d.gpu == null && d.param === read.param && d.buffer_role === role);
    // The plan's expected values are expected_<p> (serve/run_h5.py), and ref_<p> is the other side's outputs. A file
    // written before the two were kept apart holds no expected_ at all, and its ref_ is the plan's array unless ref_ is
    // the other side here.
    const older = !(meta.datasets || []).some(d => d && d.buffer_role === "expected");
    const kb = ds(read.role), ka = read.a === "ref" ? ds("ref") : null;
    const ke = !read.e ? null : ds("expected") || (older && read.a !== "ref" ? ds("ref") : null);
    if (!kb || (read.a === "ref" && !ka)) return { failed: true, why: "the .h5 does not hold this buffer" };
    const slice = (d) => postReq("h5_slice", { path: read.path, dataset: d.key, offset: 0, count: read.n, exact: true });
    const [sb, sa, se] = await Promise.all([slice(kb), ka ? slice(ka) : null, ke ? slice(ke) : null]);
    for (const p of [sb, sa]) if (p && !p.ok) return p;
    const why = Object.values(Object.assign({}, sb.full_fetch_failed, sa && sa.full_fetch_failed)).join("; ");
    const R = OutputPaneRender;
    return R.ovFileResult(read, R.ovExactValues(sb), sa ? R.ovExactValues(sa) : null, why,
                          se && se.ok ? R.ovExactValues(se) : null);
  }

  function redrawDetail(key, DETAIL) {
    const build = DETAIL(key);
    const tr = [...document.querySelectorAll("#ovBody tr.ov-bufrow")].find(x => x.dataset.okey === key);
    const box = tr && tr.nextElementSibling && tr.nextElementSibling.querySelector(".ov-detail");
    if (!box || !build) return;
    const had = box.contains(document.activeElement);
    box.innerHTML = build();
    wireOverviewLinks(box);
    const peek = tr.querySelector("td.ov-bpeek"), html = OutputPaneRender.ovPeek && OutputPaneRender.ovPeek(key);
    if (peek && html != null && peek.innerHTML !== html) peek.innerHTML = html;
    const top = [...box.querySelectorAll("button.ov-more")].find(x => !x.dataset.end);
    if (had && top) top.focus({ preventScroll: true });
  }

  function wireValues(el, r, fn) {
    el.querySelectorAll("a.op-tol-link").forEach(a => {
      a.onclick = (ev) => { ev.preventDefault(); selectTab("launch"); };
    });
    const open = el.querySelector("#opOpenH5"), ns = el.querySelector("#opNumscope"), out = el.querySelector("#opNsOut"),
          dl = el.querySelector("#opDownloadH5");
    if (dl) dl.onclick = async () => {
      if (!window.H5View || !H5View.download) {
        if (out) out.innerHTML = '<span class="se-note">the H5 pane is not loaded</span>';
        return;
      }
      if (out) out.innerHTML = KElapsed.wait("fetching the full buffers…");
      const d = await H5View.download(r.h5_path);
      const glimpse = d.ok && d.partial && d.partial.length
        ? ` <span class="op-beyond">glimpse only: full buffers not fetched for ${esc(d.partial.join(", "))}</span>` : "";
      if (out) out.innerHTML = d.ok
        ? `<span class="se-note">downloading <code>${esc(d.name)}</code></span>${glimpse}`
        : `<span class="badge bad">download failed</span> <span class="se-reason">${esc(d.error || "")}</span>`;
    };
    if (open) open.onclick = () => {
      if (window.H5View) (H5View.openRun || H5View.open)(r.h5_path);
      else if (out) out.innerHTML = '<span class="se-note">the H5 pane is not loaded</span>';
    };
    if (ns) ns.onclick = () => runNumscope(r, fn, out);
    wireH5Fixes(el);
    confirmH5Store(el, r);
  }

  async function post(op, body, capture) {
    const t = await Panes.httpPost("api/" + op, body || {}, { signal: capture?.signal });
    if (!t.sent) return { ok: false, error: "server unreachable" };
    return t.json || { ok: false, error: "malformed response (HTTP " + t.status + ")" };
  }

  const comparisonKey = (op, body) => JSON.stringify([op, body]);
  function comparisonOf(op, body) { return live.VIEW.comparisons.get(comparisonKey(op, body)); }
  async function comparison(op, body, capture, admits) {
    const owner = live.ownerOf(capture), key = comparisonKey(op, body);
    const kept = owner.view.comparisons.get(key);
    if (kept) return kept;
    const reply = await post(op, body, capture);
    if (live.captureCurrent(capture) && admits(reply)) live.cacheComparison(owner.view.comparisons, key, reply);
    return reply;
  }

  function paintRun(r, ctx) {
    const CUR = live.CUR;
    const c = Object.assign({}, ctx || {});
    const selectResult = c.tabChoice === undefined || c.tabChoice === live.tabChoice;
    if (live.HELD_RUN && CUR === live.workingResults.slots) live.HELD_RUN = null;
    CUR.run = r; CUR.runCtx = c;
    if (r && r.name) live.NAME = r.name;
    if (r && r.ok === true && r.h5_path && !c.invalidated) {
      try {
        document.dispatchEvent(new CustomEvent("kscope:run-h5", { detail: {
          name: c.name || r.name || live.NAME, function: c.fn || r.function || "",
          h5_path: r.h5_path, run_id: r.run_id || null,
        } }));
      } catch (e) {}
    }
    const fn = c.fn || (r && r.function) || "";
    CUR.runKey = subjKey(c.name || (r && r.name) || live.NAME, fn);
    if (!c.invalidated) storedRunLanded(r);
    CUR.runVid = resultVid(r);
    CUR.stdoutSrc = "run";
    const tim = tabEl("timing"), sd = tabEl("stdout"), det = tabEl("details");
    if (CUR.profile && !CUR.profileStaleNoted && !profileLive() && !live.profileOther()) noteStaleProfile();
    else if (CUR.profileStaleNoted && profileLive()) {
      const pt = profBody();
      if (pt) pt.querySelectorAll(".op-stalechip").forEach((n) => n.remove());
      CUR.profileStaleNoted = false;
      CUR.profileStaleWhy = null;
    }
    if (!r || r.ok !== true || c.invalidated) {
      const why = c.invalidated
        ? (c.reason || (r && r.invalidated_reason) || "the apply was rejected after this run was dispatched")
        : ((r && r.error) || "malformed response");
      const pre = !c.invalidated && r && (r.stage === "preflight" || r.code === "subject_moved") &&
        window.Boundary && Boundary.failHtml;
      // a press a public serve's GPU limit stopped is a note, not a failure (boundary_catalog.js gpuLimitHtml)
      const cut = !c.invalidated && window.Boundary && Boundary.gpuLimitCut(r);
      const html = cut ? Boundary.gpuLimitHtml(r) + e2eBarHtml(c) :
        pre ? Boundary.failHtml(r, c.redo ? c.redo.verb : null, c.redo || {}) +
        e2eBarHtml(c) :
        defaultLaunchHtml(r) +
        `<span class="badge ${!c.invalidated && r && r.code === "cancelled" ? "warn" : "bad"}">` +
        `${esc(c.invalidated ? "run invalidated" : runFailWord(r, c))}</span> ` +
        (r && r.side ? `<span class="se-note">(${esc(r.side === "original" && r.compared_with === "reference" ? "reference" : r.side)} cubin)</span> ` : "") +
        (r && r.input_set && r.input_set.only ? `<span class="se-note ov-set">data from ${esc(r.input_set.label)}</span> ` : "") +
        `<span class="se-reason">${esc(why)}</span>` +
        ((r && r.execution && window.Boundary) ? " " + Boundary.provHtml(r.execution, r.runner, null, r.params) : "") +
        ((r && r.hint) ? (window.Boundary ? Boundary.hintHtml(r.hint, r) : `<div class="bnd-hint">${esc(r.hint)}</div>`) : "") +
        ((window.StageBar && r && r.timings) ? `<div class="op-stagebar">${StageBar.html(r.timings)}</div>` : "") +
        e2eBarHtml(c) +
        sanitizerHtml(r && r.sanitizer) + sanitizeOfferHtml(r);
      if (tim) paintTiming();
      if (sd) sd.innerHTML = "";
      if (det) { det.innerHTML = keptCardsHtml() + html; wireSanitize(det); }
      setVerdict(verdictLine(r || { ok: false, error: why }, c));
      paintOverview();
      if (selectResult) revealResult("details"); else paintTabs();
      return;
    }
    const compare = r.mode === "compare" || (r.original && r.patched);
    const median = compare ? ((r.patched || {}).benchmark || {}).median_us : (r.benchmark || {}).median_us;
    const localPrev = lookMeasured(r) ? null : recordTiming(r, fn, median);
    const sp = TIMING.serverPrev ? TIMING.serverPrev(r) : undefined;
    c.prev = sp === undefined ? localPrev : sp;
    if (tim) paintTiming();
    if (sd) sd.innerHTML = compare
      ? stdoutPairHtml((r.original || {}).stdout, (r.patched || {}).stdout,
                       sideNames(r, c).b, sideNames(r, c).a)
      : stdoutHtml(r.stdout);
    if (det) {
      det.innerHTML = keptCardsHtml() + detailsHtml(r, c);
      wireSanitize(det); wireRaw(det, r);
    }
    setVerdict(verdictLine(r, c));
    paintOverview();
    reveal();
    const next = pickTab(c.verb === "time" ? "time" : "run", {
      trace: !!(CUR.trace && CUR.trace.trace), profile: !!profileLive(),
      stdout: !!stdoutText(), h5: !!r.h5_path,
    }, c.afterRun || live.AFTER);
    if (next && selectResult) revealResult(next); else paintTabs();
  }

  function wireSanitize(el) {
    if (!el) return;
    const btn = el.querySelector("#opSanitize");
    const out = el.querySelector("#opSanOut");
    if (btn) btn.onclick = async () => {
      if (!(window.SassEdit && SassEdit.rerunSanitized)) {
        if (out) out.innerHTML = '<span class="se-note">the SASS pane is ' +
          'not loaded, so there is no launch to repeat</span>';
        return;
      }
      btn.disabled = true;
      if (out) out.textContent = "";
      const r = live.CUR.run || {};
      const p = await SassEdit.rerunSanitized(true, {
        name: r.name || live.NAME,
        function: r.function || (live.CUR.runCtx || {}).fn || "",
        patch_id: r.patch_id,
      });
      if (p && p.ok === false && !p.sanitizer && (!p.stage || p.stale)) {
        btn.disabled = false;
        if (out) out.innerHTML = '<span class="badge bad">not run</span> ' +
          `<span class="se-reason">${esc(p.error || "no reply")}</span>`;
      }
    };
    el.querySelectorAll("a.op-sanline").forEach(a => {
      a.onclick = (ev) => {
        ev.preventDefault();
        const l = parseInt(a.dataset.line, 10);
        if (l && window.SrcView && SrcView.revealLine) SrcView.revealLine(l);
      };
    });
  }

  const cssEsc = (v) => (typeof window !== "undefined" && window.CSS && window.CSS.escape)
    ? window.CSS.escape(String(v)) : String(v).replace(/[^\w-]/g, "\\$&");
  const GUARD_KEYS = ["tab", "key", "path", "addr", "lbl", "pid", "run", "patch", "verb", "flag", "okey", "more", "end"];

  function guardFocus(root, first) {
    if (!root || root.__kbGuard || !window.MutationObserver) return;
    root.__kbGuard = true;
    let last = null;
    const classes = (el) => (el.getAttribute("class") || "").split(/\s+/).filter(Boolean).map((c) => "." + cssEsc(c));
    const memo = (el) => {
      const fold = el.matches("details > summary") ? classes(el.parentElement) : [];
      const sel = fold.length ? `details${fold.join("")} > summary` : el.tagName.toLowerCase() + (classes(el)[0] || "");
      const kind = fold.length > 1 ? `details${fold[0]} > summary` : "";
      const data = {};
      for (const k of GUARD_KEYS) if (el.dataset && el.dataset[k] != null) data[k] = el.dataset[k];
      const at = (q) => [...root.querySelectorAll(q)].filter(shown).indexOf(el);
      return { el, id: el.id || "", sel, data, idx: at(sel), kind, kidx: kind ? at(kind) : -1 };
    };
    let parked = null;
    root.addEventListener("focusin", (e) => { if (e.target !== root) last = memo(e.target); });
    document.addEventListener("pointerdown", (e) => {
      if (!(e.target && root.contains(e.target))) last = parked = null;
    }, true);
    root.addEventListener("focusout", (e) => {
      const m = last;
      if (!m || e.target !== m.el) return;
      if (e.relatedTarget && !root.contains(e.relatedTarget)) { last = null; return; }
      setTimeout(() => {
        if (last === m && m.el.isConnected && !root.contains(document.activeElement)) last = null;
      }, 0);
    });
    const shown = (el) => el && el.isConnected && el.checkVisibility({ visibilityProperty: true }) && !el.disabled;
    const lost = () => { const a = document.activeElement; return !a || a === document.body || a === document.documentElement; };
    const put = (el) => { el.focus({ preventScroll: true }); if (window.KTooltips) KTooltips.hide(); };
    const cancelLink = () => [...root.querySelectorAll(".op-busy-cancel a")].find(shown) || null;
    const again = (m) => {
      if (m.el.isConnected) return m.el;
      const e = m.id ? document.getElementById(m.id) : null;
      return e && root.contains(e) ? e : null;
    };
    const successor = (m) => {
      if (m.id) { const e = document.getElementById(m.id); if (shown(e) && root.contains(e)) return e; }
      const all = [...root.querySelectorAll(m.sel)].filter(shown);
      const keys = Object.keys(m.data);
      if (keys.length) {
        const e = all.find((x) => keys.every((k) => x.dataset[k] === m.data[k]));
        if (e) return e;
      }
      if (all.length) return all[Math.min(Math.max(m.idx, 0), all.length - 1)];
      const kin = m.kind ? [...root.querySelectorAll(m.kind)].filter(shown) : [];
      if (kin.length) return kin[Math.min(Math.max(m.kidx, 0), kin.length - 1)];
      return typeof first === "function" ? first() : null;
    };
    const onPark = (a, to) => a === to || (!!a && !!to && !!to.id && !to.isConnected && a.id === to.id);
    new MutationObserver(() => {
      if (parked) {
        const p = parked, a = document.activeElement, el = again(p);
        if (shown(el) && (lost() || onPark(a, p.to))) { parked = null; put(el); return; }
        if (!el || (!lost() && !onPark(a, p.to))) parked = null;
        else if (onPark(a, p.to) && cancelLink()) { p.to = cancelLink(); put(p.to); return; }
      }
      const m = last;
      if (!m || (m.el.isConnected && !m.el.disabled) || !(lost() || document.activeElement === m.el)) return;
      const el = again(m), off = !!el && el.disabled;
      const to = off ? cancelLink() || successor(m) : successor(m);
      if (off) parked = { el, id: m.id, to };
      else if (parked) parked.to = to;
      if (to && to.focus) { if (off) put(to); else to.focus({ preventScroll: true }); }
    }).observe(root, { childList: true, subtree: true, attributes: true, attributeFilter: ["disabled"] });
    root.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || e.defaultPrevented || e.ctrlKey || e.metaKey || e.altKey) return;
      const t = e.target;
      if (!t || !t.closest || t.closest("dialog, .monaco-editor")) return;
      const d = t.closest("details[open]");
      const sum = d && d.querySelector(":scope > summary");
      if (!d || !sum || !root.contains(d) || t === sum) return;
      if (d.closest(".pane-header, .pane-menu") || !sum.getClientRects().length) return;
      e.preventDefault();
      e.stopPropagation();
      d.open = false;
      sum.focus({ preventScroll: true });
    });
  }

  const ADV_KEY = "ks:paneOptionsOpen";
  const ADV = {
    waveform: { after: () => $("opTraceSizeSlot"), place: (p, tab) => tab.querySelector(".op-wavehead").after(p) },
    sasstrace: { after: () => $("opLaunchNow"), place: (p, tab) => tab.querySelector(".op-st-runbar").after(p) },
    profile: { after: () => $("opProfNow"), place: (p) => $("opProfTop").after(p) },
  };
  const ADV_OPEN = new Set((() => {
    try { const a = JSON.parse(sessionStorage.getItem(ADV_KEY)); return Array.isArray(a) ? a : []; }
    catch (e) { return []; }
  })());
  const advSig = {}, advEls = {};

  function advParts(t) {
    const tab = document.querySelector(`#opBody .op-tab[data-tab="${t}"]`);
    if (!tab) return null;
    let { panel, btn } = advEls[t] || {};
    if (!panel) {
      panel = document.createElement("div");
      panel.className = "op-adv"; panel.id = "opAdv-" + t; panel.hidden = true;
      panel.setAttribute("role", "group");
      panel.setAttribute("aria-label", UICaps.outputLabel(t) + " advanced options");
      ADV[t].place(panel, tab);
      btn = document.createElement("button");
      btn.type = "button"; btn.className = "op-adv-toggle"; btn.id = "opAdvBtn-" + t; btn.dataset.adv = t;
      btn.textContent = "Advanced options";
      btn.setAttribute("aria-controls", panel.id);
      btn.dataset.notSetting = "opens this pane's settings";
      btn.onclick = () => setOptionsOpen(t, panel.hidden);
      advEls[t] = { panel, btn };
    }
    return { tab, panel, btn };
  }

  function advSpecs(t, tab, panel) {
    const shown = new Set();
    for (const el of tab.querySelectorAll("[data-setting]"))
      if (!panel.contains(el) && !el.closest("[hidden]")) shown.add(el.dataset.setting);
    return KSettings.SPECS.filter(s => s.paneTab === t && KSettings.visible(s) && !shown.has(s.id));
  }

  function paintOptions(t) {
    const P = ADV[t] && window.KSettingsDialog && KSettingsDialog.mountRows ? advParts(t) : null;
    if (!P) return;
    const { tab, panel, btn } = P;
    let at = ADV[t].after();
    while (at && at.nextElementSibling && at.nextElementSibling !== btn && at.nextElementSibling.matches(".op-sect-why"))
      at = at.nextElementSibling;
    const specs = advSpecs(t, tab, panel);
    const open = ADV_OPEN.has(t) && specs.length > 0;
    const off = !at || !specs.length || (ADV[t].after() === $("opLaunchNow") && live.VIEW.TAB !== t);
    if (!off && btn.previousElementSibling !== at) at.after(btn);
    if (btn.hidden !== off) btn.hidden = off;
    if (btn.getAttribute("aria-expanded") !== String(open)) btn.setAttribute("aria-expanded", String(open));
    if (panel.hidden === open) panel.hidden = !open;
    const sig = specs.map(s => s.id).join(",");
    if (!open || advSig[t] === sig) return;
    const a = document.activeElement, id = a && panel.contains(a) ? a.id : "";
    advSig[t] = sig;
    KSettingsDialog.mountRows(panel, specs, { strip: UICaps.outputLabel(t) });
    if (id) $(id)?.focus({ preventScroll: true });
  }

  function setOptionsOpen(t, on) {
    if (on) ADV_OPEN.add(t); else ADV_OPEN.delete(t);
    try { sessionStorage.setItem(ADV_KEY, JSON.stringify([...ADV_OPEN])); } catch (e) { /* this page only */ }
    paintOptions(t);
  }

  function openOptions(t, opts) {
    opts = opts || {};
    if (!ADV[t]) return;
    if (window.Panes && Panes.setPaneVisible) Panes.setPaneVisible("output", true);
    selectTab(t);
    const P = advParts(t);
    if (!P) return;
    const sel = opts.focus ? `[data-setting="${cssEsc(opts.focus)}"]` : "";
    const ownOf = () => sel ? [...P.tab.querySelectorAll(sel)].find(el => !P.panel.contains(el) && !el.closest("[hidden]")) : null;
    const own = ownOf();
    if (!own) setOptionsOpen(t, true);
    let target = own || null;
    if (opts.focus && !own) {
      target = P.panel.querySelector(`.kss-row[data-id="${cssEsc(opts.focus)}"]`);
    } else if (opts.group) {
      target = [...P.panel.querySelectorAll(".kss-group")].find(h => h.textContent === opts.group) || null;
    }
    const el = target || P.panel;
    el.scrollIntoView({ block: target && opts.focus ? "center" : "start" });
    if (!target || !opts.focus) return;
    target.classList.add("kss-flash");
    setTimeout(() => target.classList.remove("kss-flash"), 1600);
    const ctl = target.matches(".kss-row") ? target.querySelector(".kss-in") : target;
    if (ctl && !document.body.classList.contains("ks-mobile")) ctl.focus({ preventScroll: true });
  }

  function wireOptions() {
    if (typeof MutationObserver !== "function") return;
    for (const t of Object.keys(ADV)) {
      const P = advParts(t);
      if (!P) continue;
      new MutationObserver((recs) => {
        if (live.VIEW.TAB === t && recs.some(r => r.target !== P.btn && !P.panel.contains(r.target))) paintOptions(t);
      }).observe(P.tab, { childList: true, subtree: true, attributes: true, attributeFilter: ["hidden"] });
    }
    for (const ev of ["kscope:status", "kscope:boundary-probe", "kscope:server-settings"])
      document.addEventListener(ev, () => { if (ADV[live.VIEW.TAB]) paintOptions(live.VIEW.TAB); });
  }

  window.OutputPaneViews = {
    bind, tabEl, stdoutText, tabHas, lookPick, freshOn, lookTabMark, lookMissTip,
    staleChip, staleOf, setTimelineOnly, paintTabs, selectTab, hasProfileFor, openRunH5,
    recordedShown, restingHtml, storedReading, paintResting, setVerdict, headUpLine,
    syncHeadUp, holdVerdictCore, runBuilt, earlierChip, markProfileEarlier, markStale,
    reveal, traceShown, traceSummary, verdictProvNow, ovFollowVerdict, syncTabProv,
    observeTabProv, paintOverview, wireOverviewLinks, readH5More, sliceH5More,
    redrawDetail, wireValues, post, comparisonKey, comparisonOf, comparison, paintRun, wireSanitize,
    guardFocus, advParts, advSpecs, paintOptions, setOptionsOpen, openOptions, wireOptions,
    busyTiming,
  };
})();
