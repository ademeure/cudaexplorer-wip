"use strict";
// The Profile tab (NCU), and each result tab beside its previous comparable run or a picked state.
(function () {
  let $, beginRead, cacheComparison, captureCurrent, chip, clockChip, comparison, comparisonKey, comparisonOf,
      CUR, e2eBarHtml, esc, failWord, finishRead, fmtBytes, fmtNum, fnShort, forgetRead, keptCardsHtml, ktimeLive, ktimeOf,
      ktimeWithheldCount, ktimeWithheldOf, ktMB, lookMeasured, lookTag, paintOverview, paintTabs, paintTiming,
      pickTab, planChips, post, resultVid, reveal, revealResult, selectedResults, selectTab, setVerdict, staleChip, storedLanded,
      subjKey, tabEl, TIMING, VIEW, VS_KEY, withDefaultLaunchBadge, live, lookShort, earlierOf,
      markProfileEarlier, keepFocusIn, listFresh, otherBuildChip, otherBuildHtml, otherVersionOf, ownRows,
      pickerEntries, runPickerHtml, STATEV;
  // A compare refusal's hint in a title or a one-line note: the plain sentence for a person (boundary.js hintText),
  // since a hint written for agents names ops and request keys.
  function pageHint(d) {
    if (!d || !d.hint) return "";
    const code = d.code || (Array.isArray(d.codes) ? d.codes[0] : null);
    return window.Boundary && Boundary.hintText ? Boundary.hintText(d.hint, { code, detail: d.detail }) : d.hint;
  }
  function bind(h) {
    ({ $, beginRead, cacheComparison, captureCurrent, chip, clockChip, comparison, comparisonKey,
        comparisonOf, CUR, e2eBarHtml, esc, failWord, finishRead, fmtBytes, fmtNum, fnShort, forgetRead, keptCardsHtml,
        ktimeLive, ktimeOf, ktimeWithheldCount, ktimeWithheldOf, ktMB, lookMeasured, lookTag, paintOverview,
        paintTabs, paintTiming, pickTab, planChips, post, resultVid, reveal, revealResult, selectedResults, selectTab,
        setVerdict, staleChip, storedLanded, subjKey, tabEl, TIMING, VIEW, VS_KEY, withDefaultLaunchBadge, live,
        lookShort, earlierOf, markProfileEarlier, keepFocusIn, listFresh, otherBuildChip, otherBuildHtml,
        otherVersionOf, ownRows, pickerEntries, runPickerHtml, STATEV } = h);
  }
  // The profile that belongs with the current run, or any profile when no run is shown.
  function profileLive() {
    if (!CUR.profile) return null;
    // A stored profile of the subject on screen is live whatever run is kept, unless that run ran another build.
    const storedHere = CUR.profile.stored && CUR.profileKey === VIEW.STORED.key;
    if (storedHere) return CUR.run && CUR.runKey === CUR.profileKey && CUR.profileVid && CUR.runVid &&
      CUR.profileVid !== CUR.runVid ? null : CUR.profile;
    if (CUR.run && CUR.profileKey && CUR.runKey && CUR.profileKey !== CUR.runKey) return null;
    if (CUR.run && CUR.profileVid && CUR.runVid && CUR.profileVid !== CUR.runVid) return null;
    return CUR.profile;
  }
  const NCU_TILES = [
    ["duration_ns", "duration (ncu)", fmtDurNs, "gpu__time_duration.sum",
     "GPU time ncu measured, in ncu's own frame (the line under the tiles says which); " +
     "not the Timing tab's median, which is measured in its own frame"],
    ["compute_sm_pct", "SM throughput", fmtPctTile, "sm__throughput.avg.pct_of_peak_sustained_elapsed",
     "how busy the SMs were, as a share of their peak sustained throughput"],
    ["dram_pct", "DRAM throughput", fmtPctTile, "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
     "DRAM bandwidth used, as a share of the peak"],
    ["achieved_occupancy_pct", "occupancy", fmtPctTile, "sm__warps_active.avg.pct_of_peak_sustained_active",
     "warps resident on an SM, as a share of the most it can hold"],
    ["l1_hit_pct", "L1 hit rate", fmtPctTile, "l1tex__t_sector_hit_rate.pct",
     "share of L1 sectors that hit"],
    ["l2_hit_pct", "L2 hit rate", fmtPctTile, "lts__t_sector_hit_rate.pct",
     "share of L2 sectors that hit"],
    ["registers_per_thread", "regs / thread", (v) => String(Math.round(v)), "launch__registers_per_thread",
     "registers each thread holds"],
    ["waves_per_sm", "waves / SM", (v) => fmtNum(+v.toFixed(2)), "launch__waves_per_multiprocessor",
     "how many full rounds of blocks each SM runs"],
  ];
  // Memory tiles read ncu's raw metrics (an uncollected one is not drawn): DRAM bytes and bank conflicts.
  // The summary key comes first; the producer maps each arch's own counter there (fbpa__ on sm_120).
  const NCU_MEM_TILES = [
    ["dram_bytes_read", "dram__bytes_read.sum", "DRAM read", (v) => fmtBytes(v),
     "bytes read from DRAM"],
    ["dram_bytes_write", "dram__bytes_write.sum", "DRAM written", (v) => fmtBytes(v),
     "bytes written to DRAM"],
    [null, "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum", "smem bank conflicts",
     (v) => Math.round(v).toLocaleString("en-US"),
     "extra shared-memory wavefronts caused by bank conflicts (0: conflict-free)"],
    [null, "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.pct", "load sector use", fmtPctTile,
     "useful bytes per 32-byte sector a global load fetched (100%: fully coalesced)"],
  ];
  const NCU_STALL_WORDS = {
    long_scoreboard: ["Long Scoreboard", "waiting for a global or local memory result"],
    short_scoreboard: ["Short Scoreboard", "waiting for shared memory or a special-function result"],
    barrier: ["Barrier", "waiting at a block barrier (__syncthreads)"],
    membar: ["Membar", "waiting at a memory fence"],
    mio_throttle: ["MIO Throttle", "the shared-memory / special-instruction queue was full"],
    lg_throttle: ["LG Throttle", "the local/global memory queue was full"],
    tex_throttle: ["Tex Throttle", "the texture queue was full"],
    math_pipe_throttle: ["Math Pipe Throttle", "the math pipe was busy"],
    wait: ["Wait", "a fixed-latency dependency"],
    not_selected: ["Not Selected", "ready, but another warp issued"],
    no_instruction: ["No Instruction", "no instruction fetched yet (a branch or an icache miss)"],
    branch_resolving: ["Branch Resolving", "waiting for a branch target"],
    dispatch_stall: ["Dispatch Stall", "the dispatcher could not issue"],
    drain: ["Drain", "waiting for memory writes to drain at exit"],
    sleeping: ["Sleeping", "the warp was asleep (nanosleep)"],
    misc: ["Misc", "a miscellaneous reason"],
  };
  // The largest stall reason ({key, v}), the issuing `selected` excluded.
  function topStallOf(rec) {
    const R = (rec && rec.stalls && rec.stalls.reasons) || {};
    let best = null;
    Object.keys(R).sort().forEach((k) => {
      const v = R[k];
      if (k === "selected" || typeof v !== "number" || !Number.isFinite(v) || v <= 0) return;
      if (!best || v > best.v) best = { key: k, v };
    });
    return best;
  }
  // The Profile tab holds its own settings above the result, written to KSettings for launchpane.js's verb.
  function profBody() { return $("opProfBody") || tabEl("profile"); }
  // the sets that feed the SASS pane's ncu column (as settings.js launch.profileMode help says)
  const PROF_STALLS = ["full", "full_no_pm", "detailed", "sections"];
  // What the chosen set collects, as the mode's hover, not a line of its own. The report box beside
  // it names the .ncu-rep, so this does not say it again. A help tip is one short sentence, at most 90 characters
  // (test_helptips_ui.py). The stalled rows are the SASS pane's ncu column; PM sampling's timelines make a long
  // kernel's report large, which is why full_no_pm, the default, leaves it out.
  function profSetNote(mode) {
    const m = String(mode || "");
    const which = m === "metrics" ? "the headline counters only, the cheapest mode"
      : m === "full_no_pm" ? "every counter and per-row SASS stalls, without PM sampling"
      : m === "hardware" ? "full_no_pm without the passes that instrument the SASS"
      : PROF_STALLS.indexOf(m) >= 0 ? "the counters and the SASS rows where the kernel stalled"
      : "the counters only, with no stalls per SASS row";
    return `${m}${m === "full_no_pm" ? " (default)" : ""}: ${which}.`;
  }
  // A deployment that cannot profile (Boundary.profileUnavailable) greys the settings; stored profiles still open.
  function profileUnavailable() {
    try {
      const w = typeof Boundary !== "undefined" && Boundary && typeof Boundary.profileUnavailable === "function"
        ? Boundary.profileUnavailable() : null;
      return typeof w === "string" && w.trim() ? w.trim() : null;
    } catch (e) { return null; }
  }
  // A cpu-only server profiles nothing (panes_base.js cpuOnlyNow): stored profiles open with no profile settings.
  const cpuNow = () => typeof window !== "undefined" && !!(window.Panes && Panes.cpuOnlyNow && Panes.cpuOnlyNow());
  // the compare choice's place on the action line, after the button and its reason (paintVsMode); the settings after it
  // wrap to the next row before it does
  const VS_MODE_SLOT = `<span class="op-vs-slot" id="opProfVsMode"></span>`;
  function profileTopHtml() {
    // the verb button stays for paintTabActions, which hides it on a cpu-only server
    if (typeof cpuNow === "function" && cpuNow())
      return `<div class="op-sect-bar"><button type="button" class="op-sect-verb" id="opProfNow" data-verb="profile" ` +
        `data-launch-verb="profile" data-launch-label="Run NCU profile" hidden style="display:none">Run NCU profile</button>` +
        VS_MODE_SLOT + `</div>`;
    const modes = (UICaps.caps.prof_modes || []).slice();
    const mode = String(KSettings.get("launch.profileMode"));
    if (modes.indexOf(mode) < 0) modes.push(mode);
    const report = !!KSettings.get("launch.profileReport");
    const no = profileUnavailable();
    const off = no ? ` disabled title="${esc("no NCU profile here: " + no)}"` : "";
    // "Auto-download .ncu-rep" keeps the report itself: the box shows it ticked and held.
    const DR = typeof window !== "undefined" ? window.DlReady : null;
    const held = !!(DR && DR.on());
    return `<div class="op-sect-bar">` +
      `<button type="button" class="op-sect-verb" id="opProfNow" data-verb="profile" ` +
      `data-launch-verb="profile" data-launch-label="Run NCU profile">Run NCU profile</button>` + VS_MODE_SLOT +
      // the hover is for the pointer; a screen reader reads the same words as the select's description
      `<label id="lxProfModeWrap" title="${esc(profSetNote(mode))}" data-tip="help">mode ` +
      `<select id="lxProfMode" data-setting="launch.profileMode" aria-label="NCU profile mode" ` +
      `aria-describedby="lxProfModeNote"${off}>${modes.map((m) =>
        `<option value="${esc(m)}"${m === mode ? " selected" : ""}>${esc(m)}</option>`).join("")}</select>` +
      `<span id="lxProfModeNote" hidden>${esc(profSetNote(mode))}</span></label>` +
      settingSelectHtml("opProfClock", "timing.ncuClock", "clocks", "NCU clock control",
        "The GPU clock while ncu profiles; the result records the policy and the measured clock", off) +
      settingSelectHtml("opProfCache", "timing.ncuCache", "caches", "NCU cache control",
        "Whether ncu flushes the caches before each replay pass; the result records which", off) +
      `<label class="op-sect-check" title="${held
        ? "Auto-download .ncu-rep is on, so every profile keeps its .ncu-rep"
        : "Bring back Nsight Compute's own report file with each profile (on by default)"}" data-tip="help">` +
      // a next-profile setting, so its words say so: beside a stored card's "no .ncu-rep", a bare "keep .ncu-rep"
      // ticked read as a contradiction
      `<input type="checkbox" id="lxProfReport" data-setting="launch.profileReport"${report || held ? " checked" : ""}${off || (held ? " disabled" : "")}>` +
      ` next profile keeps .ncu-rep</label>` +
      // only a deployment that cannot profile takes a line here; what a mode collects is the mode's hover
      `</div><div class="op-sect-note" id="opProfNote"${no ? ` title="A stored profile of this kernel still opens below"` : ""}>` +
      `${no ? esc("no NCU profile here: " + no) : ""}</div>`;
  }
  // The NCU frame's settings (timing.ncuClock, timing.ncuCache) apply to profiling only, so they sit with the
  // profile settings, each a select over its KSettings options.
  function settingSelectHtml(id, key, word, aria, title, off) {
    const spec = KSettings.spec(key) || {};
    const opts = typeof spec.options === "function" ? spec.options() : (spec.options || []);
    const cur = String(KSettings.get(key));
    return `<label title="${esc(title)}" data-tip="help">${esc(word)} ` +
      `<select id="${id}" data-setting="${key}" aria-label="${esc(aria)}"${off || ""}>${opts.map((o) =>
        `<option value="${esc(o.v)}"${String(o.v) === cur ? " selected" : ""}>${esc(o.l)}</option>`).join("")}</select></label>`;
  }
  function paintProfileTop() {
    const top = $("opProfTop");
    if (!top) return;
    top.innerHTML = profileTopHtml();
    const pm = $("lxProfMode"), pr = $("lxProfReport"), pc = $("opProfClock"), pk = $("opProfCache");
    if (pc) pc.onchange = () => KSettings.set("timing.ncuClock", pc.value);
    if (pk) pk.onchange = () => KSettings.set("timing.ncuCache", pk.value);
    if (pm) pm.onchange = () => KSettings.set("launch.profileMode", pm.value);
    if (pr) pr.onchange = () => KSettings.set("launch.profileReport", pr.checked);
    if (window.LaunchPanel && LaunchPanel.paintTabActions) LaunchPanel.paintTabActions();
    paintVsMode("ncu");
  }
  // The empty tab says what a profile is and how this reader gets one. A visitor (a preview with nobody signed in)
  // cannot run, so theirs names the account and never a button that does nothing for them.
  const PROFILE_WHAT = "An NCU profile is NVIDIA Nsight Compute’s measurement of one run of this kernel: " +
    "its hardware metrics and, in the default mode, the SASS rows where it stalled.";
  const PROFILE_EMPTY = `No profile yet. ${PROFILE_WHAT} <b>Run NCU profile</b> to measure a run of your own.`;
  const PROFILE_EMPTY_VISITOR = `${PROFILE_WHAT} It is measured on a run of your own, which needs an account: ` +
    "log in, run NCU profile, and your profile lands here.";
  const visitorNow = () => !!(window.Panes && Panes.preview && Panes.preview()) && !(window.KLine && KLine.on());
  // A deployment that takes no profile says so once, in the note above, rather than show the same text twice.
  function paintProfileEmpty(force) {
    const b = $("opProfBody");
    if (b && (force || !CUR.profile))
      b.innerHTML = profileUnavailable()
        ? `<div class="op-prof-empty" hidden></div>`
        : (typeof cpuNow === "function" && cpuNow()) ? `<div class="op-prof-empty">No recorded profile.</div>`
        : `<div class="op-prof-empty">${visitorNow() ? PROFILE_EMPTY_VISITOR : PROFILE_EMPTY}</div>`;
    paintVsMode("ncu");
  }

  // The stored profile follows the subject: entering the tab asks for it, as does a subject landing while the tab is
  // on screen. A card of another subject gives way to the empty state; CUR.profile is kept.
  function onProfileSubject(e) {
    const d = (e && e.detail) || {};
    if (d.phase === "prepare" || !d.file) return;
    const key = subjKey(String(d.file).replace(/\.json$/, ""), d.func || "");
    const b = $("opProfBody");
    if (b && CUR.profile && CUR.profileKey !== key && !b.querySelector(".op-prof-empty")) {
      b.innerHTML = "";
      paintProfileEmpty(true);
    } else if (b && CUR.profile && CUR.profile.ok === true && CUR.profileKey === key &&
               CUR.profileCtx && profileLive() === CUR.profile && b.querySelector(".op-prof-empty")) {
      b.innerHTML = ncuCardHtml(CUR.profile, CUR.profileCtx.top, CUR.profileCtx.fn);
      metaTip(b);
      wireNcuVs(b, CUR.profile, CUR.profileCtx);
    }
    if (VIEW.TAB !== "profile") return;
    // Ask after this event's other listeners (sassedit.js reads #func and its NAME, and keeps one ask in flight);
    // a stored profile never reveals a closed pane.
    setTimeout(() => {
      try {
        // only for the subject the editor shows, or it would fetch the wrong card
        const se = window.SassEdit && SassEdit.subject ? SassEdit.subject() : null;
        if (se && subjKey(se.name, $("func") ? $("func").value : "") !== key) return;
        if (window.SassEdit && SassEdit.loadStoredProfile) SassEdit.loadStoredProfile();
      } catch (err) {}
    }, 0);
  }
  function fmtDurNs(ns) {
    if (ns >= 1e6) return (ns / 1e6).toFixed(2) + " ms";
    if (ns >= 1e3) return (ns / 1e3).toFixed(2) + " µs";
    return fmtNum(ns) + " ns";
  }
  function fmtPctTile(v) { return v.toFixed(1) + "%"; }
  // A root-absolute anchor escapes the gateway mount (its shim rewrites fetch/XHR only) and 404s; relative works.
  function appHref(u) {
    return typeof u === "string" && u.charAt(0) === "/" && u.charAt(1) !== "/"
      ? u.slice(1) : u;
  }
  // The card's one primary action, the .ncu-rep download, in the page's primary look (the H5 card's .h5-primary), or a
  // short "no .ncu-rep"; then "auto-download" where a next profile could download, and the mark of a download this page
  // started. One group at the title line's end, so it shows wherever the title does; a narrow card wraps it whole.
  // Why there is no report, or a note on the one there is, is its own line under the title (reportWhyHtml).
  function reportLinkHtml(rep, stored, r) {
    if (!rep) return "";
    const DR = typeof window !== "undefined" ? window.DlReady : null;
    // the serve unpacks a stored .ncu-repz, so the file saved is the plain .ncu-rep Nsight Compute opens
    const fname = rep.filename ? String(rep.filename).replace(/\.ncu-repz$/, ".ncu-rep") : "";
    const lead = rep.stored && rep.download
      ? `<a class="se-btn h5-primary ncu-dl" style="text-decoration:none" href="${esc(appHref(rep.plain_download || rep.download))}" ` +
        `download="${esc(fname || "profile.ncu-rep")}" title="Saves ${esc(fname || "the .ncu-rep")} ` +
        `to your computer, to open in Nsight Compute.">` +
        `&#8681; Download .ncu-rep${String(rep.filename || "").endsWith(".ncu-repz") ? "" :
          ` <span class="ncu-bytes">${esc(fmtBytes(rep.bytes))}</span>`}</a>`
      // a stored card's tip says what to do, not where the card came from (a tutorial bundle ships none)
      : `<span class="se-note ncu-norep-tag"${stored ? ` title="Profile again to get a .ncu-rep."` : ""}>` +
        `no .ncu-rep</span>`;
    // A next profile downloads its report where this one's downloads, or where this one never asked for it; not on a
    // stored card that kept none, nor where the serve could not keep a report it was asked for.
    const offers = (rep.stored && rep.download) || (!stored && !rep.requested);
    return `<span class="ncu-dlgroup">` + lead + (offers ? autoDlHtml() : "") +
      (DR && rep.stored && rep.download ? DR.markHtml(DR.ncuKey(rep)) : "") + `</span>`;
  }
  // The line under the title that says why there is no .ncu-rep, or notes how the one there came back. Whole, never
  // cut: it has its own line.
  function reportWhyHtml(rep, stored) {
    if (!rep) return "";
    // a report that came back another way than asked (no volume sink)
    if (rep.stored && rep.download) return rep.note ? `<div class="ed-stopgap ncu-norep">${esc(rep.note)}</div>` : "";
    // A stored card says what is true now, "no .ncu-rep" in its title, and its tip what to do; why that old profile
    // kept none ("not shipped with the tutorial bundle") is history, so it gets no line.
    if (stored) return "";
    // the box's own words, "next profile keeps .ncu-rep" (profileTopHtml)
    const why = !rep.requested
      ? ((typeof KSettings !== "undefined" && KSettings.get("launch.profileReport"))
        ? "not kept: this profile ran with \u201cnext profile keeps .ncu-rep\u201d off; profile again to keep one"
        : "not kept: tick \u201cnext profile keeps .ncu-rep\u201d above, then profile again")
      : (rep.why || "the raw report was requested but not stored");
    return `<div class="ed-stopgap ncu-norep">${esc(why)}</div>`;
  }
  // Whether a new profile could download its report here: a cpu-only server, or one whose probe said it cannot
  // profile, brings none, so the box is hidden there (and shown again if the probe changes its mind).
  function autoDlPossible() { return !cpuNow() && !profileUnavailable(); }
  // "Auto-download .ncu-rep" (dlready.js): a quiet box beside the download, so the download stays the card's one
  // main action. Its words leave ".ncu-rep" to the button beside it and to the tip.
  function autoDlHtml() {
    if (typeof KSettings === "undefined" || !KSettings.spec || !KSettings.spec("launch.profileAutoDownload")) return "";
    const on = KSettings.get("launch.profileAutoDownload") === true;
    return `<label class="ncu-autodl"${autoDlPossible() ? "" : " hidden"} title="Auto-download .ncu-rep: save each ` +
      `new profile's .ncu-rep to your computer as soon as it exists" data-tip="help"><input type="checkbox" ` +
      `id="opProfAutoDl" data-setting="launch.profileAutoDownload"${on ? " checked" : ""}> auto-download</label>`;
  }
  // Every drawn box follows the setting and the server, and every mark its download: on a change, on a probe, and when
  // a card held aside while history was on screen comes back (outputpane.js resumeResultView).
  function syncAutoDl() {
    if (typeof document === "undefined" || typeof KSettings === "undefined") return;
    if (window.DlReady && DlReady.repaintMarks) DlReady.repaintMarks();
    const on = KSettings.get("launch.profileAutoDownload") === true, ok = autoDlPossible();
    document.querySelectorAll("#opProfAutoDl").forEach((cb) => {
      cb.checked = on;
      const label = cb.closest && cb.closest("label");
      if (label) label.hidden = !ok;
    });
  }
  function pdRow(r) {
    const col = r.direction === "better" ? "var(--ok)" : r.direction === "worse" ? "var(--bad)" : "";
    const rel = (r.rel_pct == null) ? "—" : (r.rel_pct > 0 ? "+" : "") + r.rel_pct.toFixed(1) + "%";
    return `<tr title="${esc(r.raw || "")}" data-tip="row"><td>${esc(r.label)}</td>` +
      `<td style="text-align:right">${r.ref == null ? "—" : esc(fmtNum(r.ref))}</td>` +
      `<td style="text-align:right">${r.cur == null ? "—" : esc(fmtNum(r.cur))}</td>` +
      `<td style="text-align:right${col ? ";color:" + col : ""}">${esc(rel)}</td></tr>`;
  }
  // A stored stamp in the reader's clock and the pane's one short form, the full stamp on hover (fmt.js, docs/WEBUI_MAP.md
  // "Compact time stamps"); without fmt.js (a node harness) the stored text, cut as before.
  function whenShort(v) {
    return typeof fmtWhenShort === "function" ? fmtWhenShort(v) : String(v || "").slice(5, 16).replace("T", " ");
  }
  function whenFull(v) {
    return typeof fmtWhenFull === "function" ? fmtWhenFull(v) : String(v || "").slice(0, 19).replace("T", " ");
  }
  function whenHtml(v) {
    const s = whenShort(v), f = whenFull(v);
    return s ? `<span title="${esc(f)}">${esc(s)}</span>` : "";
  }
  function profileDiffHtml(d, words) {
    if (!d || typeof d !== "object" || !("comparable" in d)) return "";
    const W = Object.assign({ ref: "reference", cur: "this" }, words || {});
    const ref = d.reference || {};
    const vs = W.ref === "reference" && ref.label
      ? `<div style="font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)));opacity:.65;margin-top:2px">vs reference <code>${esc(ref.label)}</code>` +
        (ref.created_at ? " &middot; " + whenHtml(ref.created_at) : "") + `</div>` : "";
    if (d.ok === false && (d.codes || []).indexOf("no_reference") >= 0)
      // one line, in UI words (the serve's hint names the ref_set tool)
      return `<div class="se-note" style="color:var(--warn)">no reference pinned — ` +
        `pin one from the header's ref chip, then profile it once to compare</div>`;
    // the serve's words name its API ("run /api/profile once"); the page says what is missing instead
    if (d.ok === false && (d.codes || []).indexOf("no_current") >= 0)
      return `<div class="se-note">no stored profile of this kernel yet, so nothing to compare with</div>`;
    if (d.ok === false) {
      const err = d.error || "cannot diff this profile against the " + W.ref;
      // a blocker that only repeats the error's own words, with no sides to show, is not listed again under it
      const adds = (b) => b.reference != null || b.current != null || !b.detail || err.indexOf(b.detail) < 0;
      const bl = (d.blockers || []).filter(adds).map(b => `<li><b>${esc(b.code)}</b>: ${esc(b.detail || b.why || "")}` +
        ((b.reference != null || b.current != null)
          ? ` <span style="opacity:.65">(reference ${esc(String(b.reference))} &middot; this ${esc(String(b.current))})</span>` : "") +
        `</li>`).join("");
      return `<div class="se-note" style="color:var(--warn)">${esc(err)}` +
        (bl ? `<ul style="margin:4px 0 0 16px;padding:0">${bl}</ul>` : "") + `</div>`;
    }
    const st = d.stalls || {};
    const moves = (st.available && (st.moves || []).length)
      ? st.moves.map(m => `<div style="margin-left:10px">&#8594; ${esc(m.text)}</div>`).join("") : "";
    const stall = st.available
      ? `<div style="opacity:.8;margin-top:2px">${esc(st.moved_text || "")}` +
        (st.total && st.total.text ? " &middot; " + esc(st.total.text) : "") +
        (st.coverage === "partial" ? ` <span style="opacity:.7">(partial coverage` +
          ((st.missing || []).length ? ": missing " + esc((st.missing || []).join(", ")) : "") + `)</span>` : "") + `</div>`
      : `<div style="opacity:.7;margin-top:2px">stall deltas unavailable — ${esc(st.why || "")}</div>`;
    const m = d.metrics || {}, rows = m.rows || [];
    const sig = rows.filter(r => r.significant);
    const table = rows.length
      ? `<details style="margin-top:4px"><summary style="cursor:pointer;opacity:.75;font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1)))">metric deltas ` +
        `(${sig.length} significant, ${m.suppressed || 0} below the noise floor, ${m.unavailable || 0} not collected)</summary>` +
        `<table class="se-runtab" style="margin-top:4px"><thead><tr><th>metric</th><th style="text-align:right">${esc(W.ref)}</th>` +
        `<th style="text-align:right">${esc(W.cur)}</th><th style="text-align:right">&Delta;</th></tr></thead><tbody>` +
        (sig.length ? sig.map(pdRow).join("") : `<tr><td colspan="4" style="opacity:.7">no metric cleared its noise floor</td></tr>`) +
        `</tbody></table></details>` : "";
    return `<div class="ncu-diff" style="margin-top:6px;padding:6px 8px;border:1px solid var(--border);border-radius:4px">` +
      `<div style="font-weight:600">${esc(d.headline || "")}</div>` + moves + stall + vs + table + `</div>`;
  }
  function clockHtml(ncu) {
    // nested in the report when fresh; a stored one carries the record's own
    const c = (ncu && ((ncu.report && ncu.report.clock) || ncu.clock)) || null;
    if (!c || !c.control) return "";
    const ghz = (typeof c.ghz === "number" && Number.isFinite(c.ghz)) ? c.ghz.toFixed(3) + " GHz" : null;
    // the host fixed the clocks and ncu left them as they are (report.clock.fixed)
    const f = c.fixed && typeof c.fixed === "object" ? c.fixed : null;
    if (f) {
      const part = (rng, label) => rng && Number.isInteger(rng.min) && Number.isInteger(rng.max)
        ? `${label} ${rng.min === rng.max ? rng.min : rng.min + "-" + rng.max} MHz` : "";
      const all = [part(f.sm_mhz, "SM"), part(f.memory_mhz, "memory")].filter(Boolean).join(", ");
      const tip = "Clocks fixed: " + (all || "values unknown") +
        (c.held === false ? ". NVML did not confirm them just before this profile; the measured GHz is what it ran at." : "");
      return ` &middot; <span class="ncu-clock ncu-clock-fixed" title="${esc(tip)}">` +
        `clocks fixed${c.held === false ? "?" : ""}` + (ghz ? ` &middot; ${esc(ghz)}` : "") + `</span>`;
    }
    const base = c.control === "base";
    return ` &middot; <span class="ncu-clock` + (base ? " ncu-clock-base" : "") + `" title="${esc(base
        ? "Base clock, ncu's default: per-cycle figures are not comparable with a boost-clock run."
        : c.control === "boost" ? "Boost clocks requested (base where unsupported); the measured GHz is the actual clock."
        : "Clock control untouched: dynamic clocks may boost, so read the measured GHz.")}` +
      (ghz ? "" : " The GHz is not shown because measure_clock was off" + (c.reason ? " (" + esc(String(c.reason)) + ")" : "") + ".") +
      // "none" in the setting's own words (Leave clocks unchanged): "clock none" beside a measured GHz read as no clock
      `">${c.control === "none" ? "clocks unchanged" : "clock " + esc(c.control)}` + (ghz ? ` &middot; ${esc(ghz)}` : "") +
      `</span>`;
  }
  function ncuTileHtml(label, txt, help, rawName, v, cls) {
    return `<div class="ncu-tile${cls ? " " + cls : ""}" tabindex="0" title="${esc(label)}: ${esc(help)}\n${esc(rawName)}` +
      `${v != null ? " = " + esc(String(v)) : " (not collected)"}">` +
      `<div class="ncu-val">${esc(txt)}</div><div class="ncu-key">${esc(label)}</div></div>`;
  }
  // `tail`: what ends the tiles' last row (the speed-of-light button), so it costs no line of its own
  function ncuTilesHtml(s, raw, rec, tail = "") {
    const fin = (v) => typeof v === "number" && Number.isFinite(v);
    const head = NCU_TILES.map(([k, label, f, rawName, help]) =>
      // a metric ncu did not collect keeps its tile (its hover says so), quieter than the measured ones
      ncuTileHtml(label, fin(s[k]) ? f(s[k]) : "—", help, rawName, s[k], fin(s[k]) ? "" : "ncu-tile-none"));
    const st = topStallOf(rec);
    if (st) {
      const W = NCU_STALL_WORDS[st.key] || [st.key.replace(/_/g, " "), "a stall reason"];
      head.splice(3, 0, ncuTileHtml("top stall · " + fmtNum(+st.v.toFixed(2)) + " / issue", W[0],
        `${W[1]}; on average ${fmtNum(+st.v.toFixed(2))} warps stalled for it per issued instruction ` +
        `(the SASS pane's ncu column says which rows)`,
        `smsp__average_warps_issue_stalled_${st.key}_per_issue_active.ratio`, st.v, "ncu-tile-stall"));
    }
    const mem = [];
    NCU_MEM_TILES.forEach(([sk, rk, label, f, help]) => {
      const fromSum = sk != null && fin(s[sk]);
      const v = fromSum ? s[sk] : raw[rk];
      if (!fin(v)) return;
      mem.push(ncuTileHtml(label, f(v), help, fromSum && !fin(raw[rk]) ? "summary " + sk : rk, v, "ncu-tile-mem"));
    });
    return `<div class="ncu-tiles">${head.join("")}${mem.join("")}${tail}</div>`;
  }
  // The work a profile measured, in the Timing tab's speed-of-light resources (timingpane.js SOL_RESOURCES), the way
  // Nsight Compute's own rooflines count it: DRAM bytes read and written; FP32 FLOPs from the per-cycle rates of
  // SpeedOfLight_RooflineChart (FADD, FMUL and the packed FADD2 and FMUL2 count one or two, FFMA two, FFMA2 four)
  // times the elapsed cycles; and the BF16 tensor path's ops, which ncu counts as FLOPs (B200's 8192 a cycle per SM
  // is its published dense peak). A resource whose counters this profile did not collect is left out.
  function ncuSolWork(raw, s) {
    const fin = (v) => typeof v === "number" && Number.isFinite(v);
    const out = {};
    const rd = fin(raw["dram__bytes_read.sum"]) ? raw["dram__bytes_read.sum"] : s.dram_bytes_read;
    const wr = fin(raw["dram__bytes_write.sum"]) ? raw["dram__bytes_write.sum"] : s.dram_bytes_write;
    if (fin(rd) && fin(wr)) out.dram = rd + wr;
    const rate = (op) => raw[`smsp__sass_thread_inst_executed_op_${op}_pred_on.sum.per_cycle_elapsed`];
    const FP32 = [["fadd", 1], ["fmul", 1], ["ffma", 2], ["fadd2", 2], ["fmul2", 2], ["ffma2", 4]];
    const cycles = raw["smsp__cycles_elapsed.avg"];
    if (fin(cycles) && ["fadd", "fmul", "ffma"].every((op) => fin(rate(op))))
      out.fp32 = Math.round(cycles * FP32.reduce((t, [op, k]) => t + (fin(rate(op)) ? k * rate(op) : 0), 0));
    const bf16 = bf16Total(raw);
    if (bf16) out.bf16 = raw[bf16];
    return out;
  }
  // Where a profile states its dense BF16 work as one number: the all-path total, else Ampere's dense path, which has
  // no total, each also in its realtime form and at any unit (sm__, smsp__). Dense BF16 counted only per instruction
  // has none, and is refused.
  const BF16_TOTAL = /^[a-z]+__ops_path_tensor_src_bf16_dst_fp32(?:_sparsity_off)?(?:_realtime)?\.sum$/;
  const bf16Total = (raw) => Object.keys(raw).find((k) => BF16_TOTAL.test(k) && Number.isFinite(raw[k]));
  // Every tensor counter ncu sums, a path's total or one instruction's (op_hmma, op_utchmma...), with or without its
  // sparsity and its realtime form: the input type, then "on" for sparse work
  const TENSOR_SUM = /^[a-z]+__ops_path_tensor_(?:op_[a-z]+_)?src_(\w+?)(?:_sparsity_(on|off))?(?:_realtime)?\.sum$/;
  // Tensor work Timing's speed of light has no ceiling for: any type but dense BF16 (fp16, tf32, fp8, int8, fp64...),
  // or sparse work, which ncu counts against the sparse peak. Timing would read that work's time as idle and call the
  // kernel bound by DRAM or FP32, so the button refuses such a profile.
  function otherTensorWork(raw) {
    const types = new Set();
    for (const [k, v] of Object.entries(raw)) {
      const m = TENSOR_SUM.exec(k);
      if (!m || !(typeof v === "number" && v > 0)) continue;
      if (m[1] === "bf16_dst_fp32" && m[2] !== "on") {          // dense BF16 is Timing's, when its total can be read
        if (!bf16Total(raw)) types.add("bf16_dst_fp32 counted per instruction only");
        continue;
      }
      types.add(m[2] === "on" ? "sparse " + m[1] : m[1]);
    }
    return [...types];
  }
  // a count in the largest of K, M, G and T that keeps it at 1 or more: 34.02 MB, 40.89 MFLOP
  const siCount = (v, unit) => {
    const [d, p] = [[1e12, "T"], [1e9, "G"], [1e6, "M"], [1e3, "K"]].find(([d]) => v >= d) || [1, ""];
    return fmtNum(+(v / d).toPrecision(4)) + " " + p + unit;
  };
  const SOL_WORDS = { dram: ["DRAM", (v) => siCount(v, "B")], fp32: ["FP32", (v) => siCount(v, "FLOP")],
    bf16: ["BF16 tensor", (v) => (v ? siCount(v, "FLOP") : "no work")] };
  // The button that writes a profile's work into Timing's speed of light (TimingPane.setSolWork), at the end of the
  // tiles, so it costs no line; the work rides on the button, so a press needs no record.
  function solUseHtml(work, rec, other) {
    const keys = Object.keys(work);
    if (!keys.length || typeof window === "undefined" || !window.TimingPane || !TimingPane.setSolWork) return "";
    // ncu sums its counters over the launches it profiled, and Timing's median is of one launch
    const launches = ((rec || {}).compare_key || {}).launch_count;
    if (Number.isInteger(launches) && launches > 1) {
      const why = `this profile summed ${launches} launches, and Timing's median is of one`;
      return `<button type="button" class="ncu-sol-use" data-sol-refuse="${esc(why)}" title="${esc("Not offered: " +
        why + ". Profile one launch, or set this kernel's work in Timing's speed of light by hand.")}">` +
        `Use for Timing's speed of light</button>`;
    }
    if (other && other.length) {
      const why = "this profile counted tensor work Timing has no ceiling for (" + other.join(", ") + ")";
      return `<button type="button" class="ncu-sol-use" data-sol-refuse="${esc(why)}" title="${esc("Not offered: " +
        why + ", so its time would read as idle. Set this kernel's work in Timing's speed of light by hand.")}">` +
        `Use for Timing's speed of light</button>`;
    }
    const said = keys.map((k) => SOL_WORDS[k][0] + " " + SOL_WORDS[k][1](work[k])).join(", ");
    // with the caches kept warm a working set the L2 holds reads little from DRAM, so its bytes undercount a cold run
    const warm = ((rec || {}).compare_key || {}).cache_control === "none"
      ? " This profile kept the caches warm, so its DRAM bytes may be far below a cold launch's." : "";
    return `<button type="button" class="ncu-sol-use" data-sol-work-from="${esc(JSON.stringify(work))}" ` +
      `title="${esc("Set the Timing tab's speed of light for this launch from what this profile measured: " + said +
        ". A resource ncu did not count stays as it was, and the speed of light switches to its automatic " +
        "GPU ceilings, the method that reads these counts." + warm)}">Use for Timing's speed of light</button>`;
  }
  if (typeof document !== "undefined") document.addEventListener("click", (ev) => {
    const b = ev.target && ev.target.closest && ev.target.closest(".ncu-sol-use");
    if (!b || !window.TimingPane) return;
    if (b.dataset.solRefuse) {
      b.textContent = "Not set: " + b.dataset.solRefuse;
      b.classList.add("ncu-sol-refused");
      return;
    }
    const card = b.closest(".se-ncu-card");
    let work;
    try { work = JSON.parse(b.dataset.solWorkFrom); } catch (e) { return; }
    const why = TimingPane.setSolWork(work, card ? { fn: card.dataset.fn, launch: JSON.parse(card.dataset.launch || "null") } : {});
    b.textContent = why ? "Not set: " + why : "Set in Timing's speed of light";
    b.classList.toggle("ncu-sol-refused", !!why);
  });
  // ncu times one launch in its own frame (caches flushed or warm, its clock), so its duration is not Timing's warm
  // median. The frame is a chip on the title line beside the clock chip (clockHtml), from the record's compare_key
  // only, and its hover says why the two times differ; a line of its own under the tiles was a row of space on
  // every card.
  function ncuFrameHtml(rec) {
    const ck = (rec && rec.compare_key) || {};
    const bits = [];
    const n = ck.launch_count;
    if (Number.isInteger(n) && n > 1) bits.push(`${n} launches`);
    if (ck.cache_control === "all") bits.push("caches flushed");
    else if (ck.cache_control === "none") bits.push("caches warm");
    if (!bits.length) return "";
    const tip = (Number.isInteger(n) && n > 1 ? `ncu profiled ${n} launches` : "ncu profiled one launch") +
      (ck.cache_control === "all" ? ", with every cache flushed before each replay pass"
        : ck.cache_control === "none" ? ", with the caches kept warm between replay passes" : "") +
      ". Timing uses repeated launches with its own L2 and clock policy, so compare profiles with profiles.";
    return ` &middot; <span class="ncu-frame" title="${esc(tip)}">${esc(bits.join(", "))}</span>`;
  }
  // A stored profile's line: when it ran, which run, and the seeded chip (seededchip.js).
  function storedLineHtml(r) {
    const rid = String(r.run_id || "");
    const runChip = rid ? ` &middot; run <code title="${esc(rid)}">${esc(rid.slice(0, 11))}</code>` : "";
    const when = r.created_at ? String(r.created_at).replace("T", " ").slice(0, 16) : "";
    const chip = typeof SeededChip !== "undefined" ? SeededChip.provHtml(r) : "";
    // the chip's hover says a profile of yours replaces it; without a chip the line says so. A chip that is not a
    // recording's says "stored · <when>" itself, so the lead does not say "stored" again.
    const said = chip && !SeededChip.of(r);
    // a recording credits the tool that measured it, in plain words, as NVIDIA's licence for showing its numbers asks
    // (NCU-LICENCE-GB's analysis)
    const credit = chip && SeededChip.of(r) ? " &middot; recorded with NVIDIA Nsight Compute" : "";
    return `<div class="se-note ncu-stored">${said ? "profile" : "stored profile"}` + (!chip && when ? ` &middot; ${esc(when)}` : "") + runChip +
      (chip ? " " + chip : ` &middot; your own profile replaces it`) + credit + `</div>`;
  }
  function ncuPipelinesHtml(raw) {
    const rows = Object.entries(raw || {}).filter(([k]) =>
      /^(?:sm|smsp)__.*(?:pipe_|inst_executed_pipe)/.test(k) &&
      /(?:pct_of_peak_sustained_(?:active|elapsed)|inst_executed.*\.sum)$/.test(k));
    if (!rows.length) return `<div class="se-note ncu-pipelines-empty">No per-pipeline counters in this capture. Run a Full NCU profile to collect them.</div>`;
    rows.sort(([a], [b]) => a.localeCompare(b));
    return `<details class="ncu-pipelines" open><summary>Per-Pipeline Statistics (${rows.length})</summary>` +
      `<table class="se-runtab"><thead><tr><th>Counter</th><th>Value</th></tr></thead><tbody>` +
      rows.map(([k, v]) => `<tr><td><code>${esc(k)}</code></td><td>${v == null ? "—" : esc(fmtNum(v))}` +
        `${k.includes(".pct_") && v != null ? "%" : ""}</td></tr>`).join("") + `</tbody></table></details>`;
  }
  function ncuRawHtml(raw) {
    const keys = Object.keys(raw || {}).sort();
    if (!keys.length) return "";
    // separators for big numbers; small ones keep four significant digits (0.0004 must not read 0). One formatter
    // serves every row: toLocaleString with options builds a new Intl.NumberFormat per call, which over a recorded
    // profile's raw metrics took about 30 ms of a guest's first load (lane PAGE-LOAD-GB). The text is the same.
    const big = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1 });
    const val = (v) => (typeof v === "number" && Number.isFinite(v))
      ? (Number.isInteger(v) || Math.abs(v) >= 1000
        ? big.format(v)
        : String(+v.toPrecision(4)))
      : (v == null ? "—" : String(v));
    const rows = keys.map(k => `<tr data-k="${esc(k.toLowerCase())}"><td class="ncu-raw-name"><code>${esc(k)}</code></td>` +
      `<td class="ncu-raw-val" title="${esc(String(raw[k]))}">${esc(val(raw[k]))}</td></tr>`).join("");
    return `<details class="ncu-raw"><summary>raw ncu metrics (${keys.length})</summary>` +
      `<div class="ncu-raw-bar"><input type="search" class="ncu-raw-filter" data-not-setting="a filter over the metrics shown" placeholder="filter, e.g. dram" ` +
      `aria-label="Filter the raw ncu metrics by name" spellcheck="false"> ` +
      `<span class="ncu-raw-count se-note" aria-live="polite">${keys.length} of ${keys.length}</span></div>` +
      `<table class="se-runtab ncu-rawtab"><tbody>${rows}</tbody></table></details>`;
  }
  if (typeof document !== "undefined") document.addEventListener("input", (ev) => {
    const inp = ev.target;
    if (!inp || !inp.classList || !inp.classList.contains("ncu-raw-filter")) return;
    const box = inp.closest(".ncu-raw");
    if (!box) return;
    const q = inp.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    let n = 0;
    const trs = box.querySelectorAll("tr[data-k]");
    trs.forEach(tr => {
      const k = tr.dataset.k || "";
      const on = q.every(w => k.indexOf(w) >= 0);
      tr.hidden = !on;
      if (on) n++;
    });
    const c = box.querySelector(".ncu-raw-count");
    if (c) c.textContent = `${n} of ${trs.length}`;
  });
  // The card's "auto-download .ncu-rep" box: a card repaints often, so one listener serves every copy of it.
  if (typeof document !== "undefined") document.addEventListener("change", (ev) => {
    const cb = ev.target;
    if (cb && cb.id === "opProfAutoDl") KSettings.set("launch.profileAutoDownload", cb.checked);
  });
  // The title line's launch, clocks and runner are cut first when the card is narrow (style.css), so its hover says
  // the whole line, only while it is cut (helptips.js data-tip="cut"); a chip in it keeps its own hover. The line's
  // text alone runs the boundary's chips together (CSS gaps part them), so each chip and each "·"-parted piece is a
  // field: a field keeps its words on one line, and a "·" goes with the field after it, so no line ends on one.
  function metaTip(el) {
    const m = el.querySelector(".se-ncu-card .ncu-titlemeta");
    if (!m) return;
    const fields = (n) => n.nodeType === 1 && n.classList.contains("prov") ? [...n.childNodes].flatMap(fields)
      : n.textContent.split("\u00b7").map(f => f.replace(/\s+/g, " ").trim()).filter(Boolean);
    // a no-break space and a no-break hyphen keep a field ("kernelbox-mcp") whole on its line
    m.title = [...m.childNodes].flatMap(fields).map(f => f.replace(/ /g, "\u00a0").replace(/-/g, "\u2011"))
      .join(" \u00b7\u00a0");
    m.dataset.tip = "cut";
  }
  // The launch a profile ran, which Timing's speed of light must match (TimingPane.launchMismatch): its geometry, and
  // from the record its buffer counts and scalar values. A tensor map is recorded as a scalar with no ctype
  // (profile_diff.args_signature), and a run's key leaves it out (timing_verdict.launch_key), so it is left out here.
  function profileLaunch(r) {
    const L = r.launch || {}, rec = r.profile_record || null;
    const args = rec && rec.compare_key && Array.isArray(rec.compare_key.args) ? rec.compare_key.args : null;
    const ran = { grid: L.grid, block: L.block, shmem: L.shmem || 0 };     // JSON leaves out what is unknown
    if (args) ran.args = { counts: args.filter(a => a && a.kind === "buffer").map(a => a.count),
                           scalars: args.filter(a => a && a.kind === "scalar" && a.ctype).map(a => a.value) };
    return ran;
  }
  // What Timing's speed of light takes from a profile with no press (TimingPane.profileWorkFor): the work it measured,
  // the tensor work Timing has no ceiling for, its cache_control ("all" flushes before each pass, "none" keeps the
  // caches warm), the launch it ran (`ran`, with its cluster, cooperative launch and carveout), the launch as the card's
  // button compares it (`launch`), its whole argument record (profile_diff.args_signature), its params (a scalar the
  // worker sets at launch says so there, and its record holds 0) and each
  // buffer's fill as its inputs resolved it (the run reply's input.resolved, from the same producer), how many launches
  // it profiled, its GPU as any of its fields names it, and its run id.
  function profileSolWork(r) {
    if (!r || r.ok !== true) return null;
    const ncu = r.ncu || {}, raw = ncu.metrics || {}, ck = (r.profile_record || {}).compare_key || {};
    const nameOf = (g) => (typeof g === "string" ? g : (g || {}).device_name) || null;
    const inp = ck.input || {};
    return { work: ncuSolWork(raw, ncu.summary || {}), other: otherTensorWork(raw), launch: profileLaunch(r),
             ran: r.launch || null, args: Array.isArray(ck.args) ? ck.args : null,
             params: Array.isArray(r.params) ? r.params : null,
             fills: inp.applied === true && Array.isArray(inp.resolved) ? inp.resolved : null,
             cache: ck.cache_control || null, launches: ck.launch_count ?? null,
             gpu: ck.device || nameOf((r.execution || {}).gpu) || nameOf(r.gpu) || nameOf((r.seeded || {}).gpu),
             runId: ncuRunId(r) };
  }
  function ncuCardHtml(r, top, fn) {
    const ncu = r.ncu || {}, s = ncu.summary || {}, raw = ncu.metrics || {};
    const L = r.launch || {};
    const inRec = (r.run && r.run.input && r.run.input.note != null) ? r.run.input
      : ((r.input && r.input.note != null) ? r.input : null);
    const rec = r.profile_record || null;
    const launch = `<<<${(L.grid || []).join(",")} / ${(L.block || []).join(",")}>>>` +
      (L.shmem ? ` +${L.shmem}B smem` : "");
    // Room on the title line goes first to the kernel's name (its short label, the full name on hover), then to the
    // download and its box, then to a mark beside them, and last to the launch and runner, which are cut (whole on
    // hover). Docked, the tab's settings leave the card little more than this line, and the download must be on it.
    const label = typeof window !== "undefined" && window.FnNames && fn ? FnNames.label(String(fn)) : String(fn || "");
    const ran = JSON.stringify(profileLaunch(r));
    return `<div class="se-ncu-card" data-fn="${esc(String(fn || ""))}" data-launch="${esc(ran)}">` +
      `<div class="se-runtitle"><b>NCU profile</b>` +
      `<span class="ncu-titlefn">&middot; ${top ? "p" + esc(String(top)) : "original"} &middot; ` +
      `<code${label !== String(fn || "") ? ` title="${esc(fn)}"` : ""}>${esc(label)}</code></span>` +
      `<span class="ncu-titlemeta">${esc(launch)}` +
      clockHtml(ncu) + ncuFrameHtml(rec) + ` &middot; ` +
      ((window.Boundary && (r.execution || r.runner)) ? Boundary.provHtml(r.execution, r.runner, null, r.params)
        : `<span class="ed-stopgap">runner: ${esc(r.runner || "")}</span>`) +
      lookTag(r) + `</span>` + reportLinkHtml(r.report, !!r.stored, r) + `</div>` +
      reportWhyHtml(r.report, !!r.stored) +
      (r.stored ? storedLineHtml(r) : "") +
      ncuTilesHtml(s, raw, rec, solUseHtml(ncuSolWork(raw, s), rec, otherTensorWork(raw))) +
      ncuVsHtml(r) +
      (window.NcuSource ? NcuSource.cardHtml(r) : "") +
      (inRec && inRec.applied === false ? `<div class="se-note" style="color:var(--warn)">${esc(inRec.note)}</div>` : "") +
      ncuPipelinesHtml(raw) + ncuRawHtml(raw) + `</div>`;
  }
  function profileVerdictLine(r, ctx) {
    const c = ctx || {};
    if (!r || r.ok !== true) {
      const clkF = clockChip(r, c, true);
      if (window.Boundary && Boundary.gpuLimitCut(r)) return chip("profile", Boundary.gpuLimitHtml(r)) + clkF;
      return chip("profile", `<span class="badge bad">${esc(failWord(r, "profile failed"))}</span>`) +
        " " + esc((r && r.error) || "server unreachable") + clkF;
    }
    const s = (r.ncu || {}).summary || {};
    const bits = [chip("profile", `profiled ${c.top ? "p" + esc(String(c.top)) : "original"}`)];
    const clk = clockChip(r, c);
    if (clk) bits.push(clk);
    // ncu's duration is one launch in its frame: said so it is not read as Timing's median
    if (typeof s.duration_ns === "number") bits.push(chip("profile", `ncu <b>${esc(fmtDurNs(s.duration_ns))}</b>`));
    if (typeof s.compute_sm_pct === "number") bits.push(chip("profile", `SM ${esc(fmtPctTile(s.compute_sm_pct))}`));
    if (typeof s.dram_pct === "number") bits.push(chip("profile", `DRAM ${esc(fmtPctTile(s.dram_pct))}`));
    if (r.diff && r.diff.headline) bits.push(chip("profile", esc(String(r.diff.headline).slice(0, 60))));
    bits.push(...planChips(r));
    return bits.join(" &middot; ");
  }
  // A profile of another kernel or another build than the run shown, which may be the older of the two: a chip on the card's title line (U6).
  function noteStaleProfile() {
    const pt = profBody();
    const other = CUR.profileKey !== CUR.runKey;
    const whose = other ? String(CUR.profileKey) : "another build (" + String(CUR.profileVid) + ")";
    CUR.profileStaleWhy = "this profile is of " + whose + ", not the run shown" +
      ((typeof cpuNow === "function" && cpuNow()) ? "" : ": press Run NCU profile for a fresh one");
    const face = other ? "other kernel · " + String(CUR.profileKey).split(" \u00b7 ").pop()
      : "other build · " + ((typeof KVName !== "undefined" && KVName.short ? KVName.short(CUR.profileVid) : "") ||
                            lookShort(CUR.profileVid));
    const at = pt && (pt.querySelector(".se-ncu-card > .se-runtitle") || pt);
    if (at) at.insertAdjacentHTML("afterbegin", staleChip(face, CUR.profileStaleWhy) + " ");
    CUR.profileStaleNoted = true;
    paintTabs();
  }
  function paintProfile(r, ctx) {
    const c = Object.assign({}, ctx || {});
    CUR.profile = r;
    CUR.profileKey = subjKey(c.name || (r && r.name) || live.NAME, c.fn || (r && r.function) || "");
    CUR.profileVid = resultVid(r);
    CUR.profileStaleNoted = false;
    CUR.profileStaleWhy = null;
    CUR.profileCtx = { top: c.top, fn: c.fn };
    const el = profBody();
    const failed = !r || r.ok !== true;
    let failHtml = "";
    if (failed) {
      const word = failWord(r, "profile failed");
      failHtml = (window.Boundary ? Boundary.failHtml(r || { error: "server unreachable" }, "profile",
                                                      { patched: Number(c.top) > 0, word })
        : `<span class="badge bad">${esc(word)}</span> ` +
          `<span class="se-reason">${esc((r && r.error) || "server unreachable")}</span>`) +
        ((r && r.execution && window.Boundary) ? " " + Boundary.provHtml(r.execution, r.runner, null, r.params) : "");
    }
    if (el) el.innerHTML = failed ? failHtml : ncuCardHtml(r, c.top, c.fn);
    if (el && !failed) { metaTip(el); wireNcuVs(el, r, c); } else paintVsMode("ncu");
    // a profile that rode a build and measured an earlier build's code says so (outputpane.js runBuilt)
    if (!failed && earlierOf && earlierOf(r)) markProfileEarlier();
    // a profile of yours is this state's at once, listed in the words of the listing's row (runs_ops.py _verdict)
    const rec = r && r.profile_record || {}, ns = (((r && r.ncu) || {}).summary || {}).duration_ns;
    if (!c.stored && !failed) listFresh("profile", ncuRunId(r), r, { created_at: rec.created_at || r.created_at,
      gpu_type: rec.gpu_type || null, device: ((r.execution || {}).gpu || {}).device_name || null,
      verdict: typeof ns === "number" ? `ncu ${ns / 1000} us` : null });
    markProfileOther(c);
    paintProfileRuns();
    // Timing's speed of light takes this profile's counts for a launch it measured (timingpane.js profileWorkFor). With
    // the focus on the tab (a box being typed in, the Bench ledger's count) it repaints once the focus has left the
    // tab, a moment later, so a press on the tab's text that took the focus away ends with its click first.
    const tim = tabEl("timing");
    if (!tim || typeof document === "undefined" || !tim.contains(document.activeElement)) paintTiming();
    else if (!tim.dataset.solRepaint) {
      tim.dataset.solRepaint = "1";
      tim.addEventListener("focusout", function later(ev) {
        if (ev.relatedTarget && tim.contains(ev.relatedTarget)) return;
        setTimeout(() => {
          if (tim.contains(document.activeElement)) return;      // back on the tab: its next focusout repaints
          tim.removeEventListener("focusout", later);
          delete tim.dataset.solRepaint;
          paintTiming();
        }, 300);
      });
    }
    // a stored profile of another build than the run shown says so
    // (one of another version says it with its own mark, markProfileOther)
    if (!failed && c.stored && CUR.run && !profileLive() && !otherVersionOf("profile", ncuRunId(r))) noteStaleProfile();
    // a stored capture keeps the stored-captures line and moves no tab
    if (!failed && c.stored) { storedLanded(); paintTabs(); return; }
    setVerdict(withDefaultLaunchBadge(r, profileVerdictLine(r, c)), "result", "profile");
    paintOverview();
    // a stored profile never reopens a pane the user closed
    if (failed) {
      const det = tabEl("details");
      // the line over the badge names the kernel, as a failed capture's does; the badge already says "profile failed"
      if (det) det.innerHTML = keptCardsHtml() +
        (c.fn ? `<div class="se-note">${esc(fnShort(c.fn))}</div>` : "") + failHtml + e2eBarHtml(c);
      CUR.error = failHtml;
      revealResult(pickTab("error"));
    } else if (!c.stored) revealResult(pickTab("profile"));
    // A stored reply on the tab repaints the strip only: selectTab would ask again, forever with another subject's run.
    else if (VIEW.TAB === "profile") paintTabs();
  }

  // The tab's Stored runs picker, in the Warp timeline's words and groups (runPickerHtml): the state's own profiles and,
  // in the working state, every version's (pickerEntries), painted when a profile is drawn and when the stored listing
  // lands. A pick reads that profile (sassedit.js loadStoredProfile).
  function paintProfileRuns() {
    const el = $("profRuns"), st = VIEW.STORED;
    if (!el) return;
    const own = ownRows("profile") || [];      // a profile of yours that landed while the state's listing is out too
    const cur = CUR.profile && CUR.profileKey === st.key ? ncuRunId(CUR.profile) : null;
    keepFocusIn(el, () => {
      el.innerHTML = runPickerHtml({ id: "profRunSelect", cls: "op-profrun-select", label: "Stored runs",
        aria: "Choose a stored NCU profile", entries: pickerEntries("profile", own), current: cur,
        // the listing's "ncu 4 us" in the card's form, "ncu 4.00 µs"
        head: (row) => String(row.verdict || "").replace(/\bncu ([\d.]+) us\b/, (m, us) => "ncu " + fmtDurNs(us * 1000)) })
        + otherBuildHtml("profile", cur, el);
    });
  }
  function wireProfileRuns() {
    const el = $("profRuns");
    if (el) el.addEventListener("change", (e) => {
      if (e.target.matches(".op-profrun-select") && e.target.value && window.SassEdit && SassEdit.loadStoredProfile)
        SassEdit.loadStoredProfile(e.target.value);
    });
  }
  // A profile of another version wears one "other build" chip on its card's title line, judged again at each paint,
  // state move (outputpane.js followWorking) and stored listing landed (storedLanded), so a move onto its version, or a
  // rebuild of the same bytes, takes the mark off. It feeds the SASS pane's ncu column (NcuSource.adopt), whose samples
  // are the state's own, only once it is the state's: at its paint (`c`, its context), else when a move makes it so.
  function markProfileOther(c) {
    const o = CUR.profile && otherVersionOf("profile", ncuRunId(CUR.profile));
    if (c && CUR.profileCtx) CUR.profileCtx.adopt = c;
    if (!o && CUR.profileCtx && CUR.profileCtx.adopt && window.NcuSource) {
      NcuSource.adopt(CUR.profile, CUR.profileCtx.adopt);
      CUR.profileCtx.adopt = null;
    }
    const at = profBody()?.querySelector(".se-ncu-card > .se-runtitle");
    if (!at) return;
    at.querySelectorAll(".op-profother").forEach((n) => n.remove());
    if (o) at.insertAdjacentHTML("afterbegin", `<span class="op-profother">${otherBuildChip(o).trim()} </span>`);
  }

  // Vs previous (HISTORY_STATE_CONTRACTS.md §1.3, §2.6): a result beside the previous comparable run of its kind.
  // The serve picks B by the lens's rule and fixes it by run id; replies are kept per (A, B).
  // Only the tab whose choice changed goes over the saved modes. The other tab's mode in this view may be one the
  // view was given rather than chosen, such as the Warp timeline's "previous" that a look's implicit B sets
  // (onPair), and saving it would put it over the person's saved "off".
  function vsSave(kind) {
    let modes = {};
    try {
      const saved = JSON.parse(localStorage.getItem(VS_KEY) || "null");
      if (saved && typeof saved === "object") modes = saved;
    } catch (e) {}                              // a saved value that does not parse is written over
    try { localStorage.setItem(VS_KEY, JSON.stringify({ ...modes, [kind]: VIEW.VS.mode[kind] })); } catch (e) {}
  }
  // The compare choices as KSettings pane rows (docs/SETTINGS.md "Adding a setting"). A set presses the button on
  // screen, so it runs that button's own handler; with none on screen it changes the choice the next paint reads.
  // The buttons sit on their tab's action line, after its action (VS_SLOT), so the A-vs-B line below exists only
  // while a comparison shows.
  const VS_ROW = { ncu: "output.vsProfile", kt: "output.vsKtime" };
  const VS_SLOT = { ncu: "opProfVsMode", kt: "ktVsMode" };
  const vsChanged = () => {
    if (typeof KSettings === "undefined" || !KSettings.paneChanged) return;
    KSettings.paneChanged(VS_ROW.ncu); KSettings.paneChanged(VS_ROW.kt); KSettings.paneChanged("output.vsKtimeShowB");
  };
  function vsSetMode(kind, v) {
    if (!VIEW || !VIEW.VS) return "the Execution pane is not ready";
    const b = typeof document !== "undefined" &&
      document.querySelector("#" + VS_SLOT[kind] + " .op-vs-btn[data-vs=\"" + v + "\"]");
    if (b) { b.click(); return undefined; }
    VIEW.VS.mode[kind] = v; vsSave(kind);
    return undefined;
  }
  if (typeof KSettings !== "undefined" && KSettings.define) {
    KSettings.define({ id: VS_ROW.ncu, cat: "profile", label: "Compare a profile with", type: "select",
      default: "off", page: "index",
      options: [{ v: "previous", l: "vs previous" }, { v: "reference", l: "vs pinned ref" }, { v: "off", l: "off" }],
      hint: "Show the profile beside the previous comparable one, the pinned reference's, or alone.",
      help: "The Profile tab shows the profile beside the previous comparable one, the pinned reference's, or alone",
      pane: { get: () => (VIEW && VIEW.VS ? VIEW.VS.mode.ncu : "off"), set: (v) => vsSetMode("ncu", v) } });
    KSettings.define({ id: VS_ROW.kt, cat: "ktime", label: "Compare a Warp timeline with", type: "select",
      default: "off", page: "index", options: [{ v: "previous", l: "vs previous" }, { v: "off", l: "off" }],
      hint: "Show the capture beside the previous comparable one (or the state bar's B), or alone.",
      help: "The Warp timeline tab shows the capture beside the previous comparable one (or the state bar's B), or alone",
      pane: { get: () => (VIEW && VIEW.VS ? VIEW.VS.mode.kt : "off"), set: (v) => vsSetMode("kt", v) } });
    KSettings.define({ id: "output.vsKtimeShowB", cat: "ktime", label: "A | B timelines", type: "bool", default: false,
      page: "index", help: "Draws B's timeline under A's, each on its own scale, while a comparison shows",
      pane: {
        get: () => !!(VIEW && VIEW.VS && VIEW.VS.ktShowB),
        set: (v) => {
          if (!VIEW || !VIEW.VS) return "the Execution pane is not ready";
          const ab = typeof document !== "undefined" && document.getElementById("ktVsAB");
          if (ab) { if (!!VIEW.VS.ktShowB !== !!v) ab.click(); return undefined; }
          VIEW.VS.ktShowB = !!v;
          return undefined;
        } } });
  }
  function shortVer(v) { return v ? String(v).slice(0, 6) : ""; }
  // a side's time of day in the reader's clock, as the B picker beside it shows it (whenShort), not the stored text cut
  function vsWhen(t) { return whenFull(t).slice(11, 16); }
  // one side's name: time, the build it measured and how sure that is; `state` is the state bar's B
  function vsSideHtml(cls, letter, side, pinned, state) {
    const sd = side || {};
    const ver = sd.measured_version_id || sd.version_id;
    // exact only when the run recorded the version its bytes are (§2.6); another build's recording measured nothing here
    const otherBuild = !!(sd.seeded && sd.seeded.build_match !== true);
    const match = sd.match || (sd.measured_version_id ? "exact" : otherBuild ? "unknown"
      : sd.version_id ? "probable" : "");
    const title = [sd.run_id, sd.created_at, ver ? "build " + ver : "", sd.stack_version || "",
                   ResultGpu.name(sd.gpu_type, (sd.gpu || {}).device_name || sd.device) || "", match ? "match: " + match : ""].filter(Boolean).join(" · ");
    return `<span class="op-vs-side ${cls}" title="${esc(title)}"><b>${letter}</b> ` +
      (pinned ? `<span title="picked by hand: stays until you clear it">📌</span> ` : "") +
      (state ? `<span class="op-vs-state">${esc(state)}</span> · ` : "") +
      `${esc(vsWhen(sd.created_at))}` +
      (ver && !state ? ` · ${esc(shortVer(ver))}` + (sd.stack_version && sd.stack_version !== "original"
        ? esc(" " + sd.stack_version) : "") : "") +
      (match === "probable" ? ` <span class="op-vs-prob" title="probably the same build">≈</span>` : "") +
      (sd.seeded ? ` <span class="op-vs-prob" title="${esc(sd.seeded.build_match === true
        ? "a stored recording of this build"
        : "a stored recording of another build: its numbers may not match this one")}">` +
        `${sd.seeded.build_match === true ? "recorded" : "recorded · other build"}</span>` : "") +
      lookTag(sd) + `</span>`;
  }
  // The B picker: comparable runs selectable, the rest disabled with why; allowUnknown lets ktime diff "can't tell".
  function vsPickerHtml(id, prev, cur, allowUnknown) {
    if (!(prev || []).length) return "";
    const opt = (p) => {
      const why = p.comparable === true ? "" : p.comparable === null
        ? "can't tell: " + (p.unknown || []).join(", ") + " not recorded"
        : (p.codes || (p.differs || []).map((x) => x.fact)).join(", ").replace(/_mismatch/g, " differs");
      return `<option value="${esc(p.run_id)}"${p.run_id === cur ? " selected" : ""}` +
        `${p.comparable === false || (p.comparable !== true && !allowUnknown) ? " disabled" : ""} ` +
        `title="${esc(p.run_id + (whenFull(p.created_at) ? " · " + whenFull(p.created_at) : ""))}">` +
        `${esc(whenShort(p.created_at))}` +
        (p.version_id ? ` · ${esc(shortVer(p.measured_version_id || p.version_id))}` : "") +
        (why ? ` — ${esc(why)}` : "") + `</option>`;
    };
    return `<label class="op-vs-pick">B <select id="${id}" data-not-setting="which earlier run this result is compared with" aria-label="compare with which earlier run">` +
      (cur ? "" : `<option value="" selected disabled>pick an earlier run</option>`) +
      prev.map(opt).join("") + `</select></label>`;
  }
  // The choices a tab offers now: none while it shows nothing to compare. A B picked on the state bar decides the
  // profile's comparison (its head names B), so the profile offers none then; the Warp timeline's "vs" names B.
  function vsModes(kind) {
    if (kind === "ncu") {
      const box = profBody()?.querySelector("#opProfVs");
      return box && !box.dataset.pair ? [
        ["previous", "vs previous", "this profile next to the previous comparable profile of this kernel"],
        ["reference", "vs pinned ref", "this profile next to the pinned reference's (the ref chip)"],
        ["off", "off", "this profile alone"]] : null;
    }
    if (!ktVsHost()?.dataset.run) return null;
    const p = pairNow();
    return [["previous", p ? "vs " + pairName(p) : "vs previous", p
      ? "this capture next to the capture at " + p.b + " (compare with a state, on the state bar; its ✕ returns to vs previous)"
      : "this capture next to the previous comparable capture of this kernel"],
      ["off", "off", "this capture alone"]];
  }
  // Fills a tab's compare slot with its choices and wires them: a press saves the choice and draws the comparison again.
  function paintVsMode(kind) {
    const slot = $(VS_SLOT[kind]);
    if (!slot) return;
    const modes = vsModes(kind), on = VIEW.VS.mode[kind];
    slot.innerHTML = !modes ? "" : `<span class="op-vs-mode" role="group" aria-label="compare with" ` +
      `data-setting="${VS_ROW[kind]}">` + modes.map(([v, l, t]) =>
        `<button type="button" class="op-vs-btn${on === v ? " on" : ""}" data-vs="${v}" ` +
        `aria-pressed="${on === v}" title="${esc(t)}">${esc(l)}</button>`).join("") + `</span>`;
    slot.querySelectorAll(".op-vs-btn").forEach((b) => { b.onclick = () => {
      forgetRead(kind === "ncu" ? "profileCompare" : "ktimeCompare");
      VIEW.VS.mode[kind] = b.dataset.vs; vsSave(kind); vsChanged();
      if (kind === "ncu") repaintNcuVs();
      else { ktVsHost().dataset.mode = ""; paintKtimeVs(); }
    }; });
  }

  function ncuRunId(r) {
    return (r && (r.run_id || (r.profile_record || {}).run_id || (r.profile || {}).run_id)) || null;
  }
  // The profile's comparison under its tiles: nothing while the choice is off, the A-vs-B line while a previous run is
  // looked for, and the diff. The box stays, empty, so a press of the choice has a place to draw it.
  function ncuVsHtml(r) {
    const rid = ncuRunId(r);
    // a B on the state bar: compare with B's run instead (typeof: a node harness lifts this alone)
    if (typeof pairB === "function" && pairB()) return ncuPairHtml(r);
    const mode = VIEW.VS.mode.ncu;
    let body = "";
    // a fresh profile's reply carries its diff against the reference; a stored one is asked for it (ncuRefLoad)
    if (mode === "reference")
      body = profileDiffHtml(r.diff) || (rid ? `<div class="se-note op-vs-wait">` +
        `${KElapsed.wait("reading the pinned reference's profile…")}</div>` : "");
    else if (mode === "previous")
      body = !rid ? `<div class="se-note">this profile was not stored, so it has no earlier run to compare with</div>`
        : `<div class="se-note op-vs-wait">${KElapsed.wait("finding the previous comparable profile…")}</div>`;
    const head = mode === "previous" && rid ? `<div class="op-vs-bar"><span class="op-vs-head" id="opProfVsHead"></span></div>` : "";
    return `<div class="op-vs" id="opProfVs" data-run="${esc(rid || "")}">` + head +
      (mode === "off" ? "" : `<div class="op-vs-body" id="opProfVsBody">${body}</div>`) + `</div>`;
  }
  async function ncuVsLoad(el, r, c, refRun) {
    const capture = beginRead("profileCompare", {result: "profile"});
    const rid = ncuRunId(r);
    const name = (c && c.name) || r.name || live.NAME;
    if (!rid || !name) return;
    if (refRun) VIEW.VS.pin.ncu.set(rid, refRun);
    const d = await comparison("profile_diff", refRun ? { name, run_id: rid, ref_run_id: refRun }
      : { name, run_id: rid, vs: "previous" }, capture, d => d && (d.ok || d.comparable === false));
    if (!captureCurrent(capture)) return;
    finishRead(capture);
    const box = el.querySelector("#opProfVs");
    // moved on: another run, mode or click, or a B picked meanwhile (data-pair)
    if (!box || box.dataset.run !== rid || box.dataset.pair || VIEW.VS.mode.ncu !== "previous") return;
    const prevList = (d && d.previous) ||
      comparisonOf("profile_diff", {name, run_id: rid, vs: "previous"})?.previous || [];
    const bRun = refRun ? ((d && d.reference) || {}).run_id || null
      : ((d && d.reference_selection) || {}).run_id || null;
    const head = box.querySelector("#opProfVsHead");
    // A's recording label comes from the profile on screen (an explicit diff's reply lacks it)
    const aSide = Object.assign({}, (d && d.current) || { run_id: rid, created_at: r.created_at },
                                r.seeded ? { seeded: r.seeded } : {});
    // A first profile: "B none" says it, its tip says why (as the Warp timeline's does); no second line under it.
    const first = !!d && d.ok === false && (d.codes || []).indexOf("no_previous_comparable") >= 0 && !prevList.length;
    if (head) head.innerHTML = vsSideHtml("a", "A", aSide) +
      ` vs ` + (bRun ? vsSideHtml("b", "B", Object.assign({}, d.reference,
        (prevList.find((p) => p.run_id === bRun) || {})), !!refRun) : `<span class="op-vs-side b"` +
        `${first ? ` title="${esc((d.error || "") + (pageHint(d) ? " · " + pageHint(d) : ""))}"` : ""}><b>B</b> none</span>`) +
      (bRun ? ` <span class="op-vs-foot">&Delta; = A &minus; B</span>` : "") +
      vsPickerHtml("opProfVsPick", prevList, bRun) +
      (refRun ? ` <button type="button" class="op-vs-btn" id="opProfVsClear" title="back to the run before A">✕</button>` : "");
    const body = box.querySelector("#opProfVsBody");
    if (body) body.innerHTML = !d || !("comparable" in d)
      // a transport failure or a 404 says so; it never reads as "B none"
      ? `<div class="se-note op-vs-none">${esc((d && d.error) || "server unreachable")}</div>`
      : first ? ""
      : d.ok === false && (d.codes || []).indexOf("no_previous_comparable") >= 0
      ? `<div class="se-note op-vs-none">${esc(d.error || "no earlier comparable profile")}` +
        (prevList.length ? " · the earlier ones are listed under B with their reason" : "") + `</div>`
      : profileDiffHtml(d, { ref: "B", cur: "A" });
    const pick = box.querySelector("#opProfVsPick");
    if (pick) pick.onchange = () => { if (pick.value) ncuVsLoad(el, r, c, pick.value); };
    const clr = box.querySelector("#opProfVsClear");
    if (clr) clr.onclick = () => { VIEW.VS.pin.ncu.delete(rid); ncuVsLoad(el, r, c, null); };
  }
  function wireNcuVs(el, r, c) {
    paintVsMode("ncu");
    const box = el.querySelector("#opProfVs");
    if (!box) return;
    if (box.dataset.pair) { ncuPairLoad(el, r, c); return; }
    if (VIEW.VS.mode.ncu === "previous") ncuVsLoad(el, r, c, VIEW.VS.pin.ncu.get(ncuRunId(r)) || null);
    else if (VIEW.VS.mode.ncu === "reference" && !profileDiffHtml(r.diff)) ncuRefLoad(el, r, c);
  }
  // The profile's comparison drawn again for the choice or the B of now.
  function repaintNcuVs() {
    const el = profBody(), box = el && el.querySelector("#opProfVs"), r = CUR.profile;
    if (!box || !r || r.ok !== true) { paintVsMode("ncu"); return; }
    box.outerHTML = ncuVsHtml(r);
    wireNcuVs(el, r, Object.assign({}, CUR.profileCtx || {}));
  }
  // This profile against the pinned reference's, from the serve, for a profile whose reply carried no such diff. The
  // answer is against the pin of the moment, so it is kept under that pin: a pin or a clear (refcompare.js
  // announceRef) starts a new generation, and the diff on screen asks again.
  // The diff asked again is the one on screen now: the profile tab of the view shown (a look kept from before, or
  // the working view after it), never the tab the last ask painted.
  let REF_GEN = 0;
  // (a node harness that lifts this file has no events)
  if (window.addEventListener) window.addEventListener("kernelscope:ref-changed", () => {
    REF_GEN++;
    const el = profBody(), r = CUR.profile, box = el && el.querySelector("#opProfVs");
    if (box && r && box.dataset.run === ncuRunId(r) && !box.dataset.pair && VIEW.VS.mode.ncu === "reference")
      ncuRefLoad(el, r, CUR.profileCtx);
  });
  async function ncuRefLoad(el, r, c) {
    const rid = ncuRunId(r);
    const name = (c && c.name) || r.name || live.NAME;
    if (!rid || !name) return;
    const capture = beginRead("profileCompare", {result: "profile"});
    const gen = REF_GEN, key = comparisonKey("profileRef", { name, run_id: rid, gen });
    let d = VIEW.comparisons.get(key);
    if (!d) {
      d = await post("profile_diff", { name, run_id: rid }, capture);
      if (!captureCurrent(capture)) return;
      if (gen === REF_GEN && d && (d.ok || d.comparable === false)) cacheComparison(VIEW.comparisons, key, d);
    }
    finishRead(capture);
    // a pin that changed while this was asked: the newer generation's ask paints
    if (gen !== REF_GEN) return;
    const box = el.querySelector("#opProfVs");
    if (!box || box.dataset.run !== rid || box.dataset.pair || VIEW.VS.mode.ncu !== "reference") return;
    const body = box.querySelector("#opProfVsBody");
    if (body) body.innerHTML = profileDiffHtml(d) ||
      `<div class="se-note op-vs-none">${esc((d && d.error) || "server unreachable")}</div>`;
  }

  // Compare with a state (statepair.js, §1.2, §1.7, §2.6): with a B on the state bar the tab diffs against B's run
  // at B (KPair.runAt: newest exact, else probable). PAIR_BADGE: tab -> {b, text, cls, title}.
  function pairB() {
    const P = window.KPair && KPair.get ? KPair.get() : null;
    return P && P.b ? P : null;
  }
  const pairShort = (v) => (v ? String(v).slice(0, 10) : "?");
  // the A each tab's badge was computed for (a tab without an entry keys on B alone)
  const PAIR_A = { profile: () => (CUR.profile && CUR.profile.ok === true ? ncuRunId(CUR.profile) : null) };
  function pairTabBadge(t) {
    const P = pairB(), b = VIEW.PAIR_BADGE[t];
    if (!P || !b || b.b !== P.b) return "";
    if (PAIR_A[t] && (!b.a || b.a !== PAIR_A[t]())) return "";
    return ` <span class="op-pairbadge op-pb-${esc(b.cls)}" title="${esc(b.title)}">${esc(b.text)}</span>`;
  }
  function setPairBadge(t, b) {
    const old = VIEW.PAIR_BADGE[t];
    if (old && b && old.b === b.b && old.a === b.a && old.text === b.text && old.cls === b.cls &&
        old.title === b.title) return;
    if (b) VIEW.PAIR_BADGE[t] = b; else delete VIEW.PAIR_BADGE[t];
    paintTabs();
  }
  // duration's signed Δ% (A − B): shorter reads good, below the noise floor "same"
  function ncuPairBadge(P, d, at) {
    const who = "B " + pairShort(P.b);
    if (!at) return { b: P.b, text: "—", cls: "none", title: "NCU: not run at " + who };
    if (!d || d.ok !== true) return { b: P.b, text: "—", cls: "none",
      title: "NCU: B's profile is not comparable: " + ncuPairWhy(d) };
    const row = ((d.metrics || {}).rows || []).find((x) => x && x.key === "duration_ns");
    if (!row || typeof row.rel_pct !== "number")
      return { b: P.b, text: "—", cls: "none", title: "NCU vs " + who + ": no duration on both sides" };
    if (!row.significant)
      return { b: P.b, text: "same", cls: "same", title: "NCU duration vs " + who + ": within noise (" + (row.text || "") + ")" };
    const pct = Math.round(row.rel_pct);
    return { b: P.b, text: (pct > 0 ? "+" : pct < 0 ? "−" : "±") + Math.abs(pct) + "%",
             cls: pct < 0 ? "good" : "bad", title: "NCU duration vs " + who + ", Δ = A − B: " + (row.text || "") };
  }
  function ncuPairWhy(d) {
    if (!d) return "server unreachable";
    const bl = (d.blockers || []).map((b) => b.detail || b.code).filter(Boolean);
    return bl.length ? bl.slice(0, 2).join("; ") : String(d.error || "no reason given").replace(/^cannot diff this profile against the reference: /, "");
  }
  function ncuPairHtml(r) {
    const P = pairB(), rid = ncuRunId(r);
    const bar = rid ? `<div class="op-vs-bar"><span class="op-vs-head" id="opProfVsHead"></span></div>` : "";
    const body = !rid ? `<div class="se-note">this profile was not stored, so it cannot be compared with B</div>`
      : `<div class="se-note op-vs-wait">${KElapsed.wait(`finding B's profile at ${esc(pairShort(P.b))}…`)}</div>`;
    return `<div class="op-vs" id="opProfVs" data-run="${esc(rid || "")}" data-pair="${esc(P.b)}">` + bar +
      `<div class="op-vs-body" id="opProfVsBody">${body}</div></div>`;
  }
  async function ncuPairLoad(el, r, c) {
    const capture = beginRead("profileCompare", {result: "profile"});
    const P = pairB();
    const rid = ncuRunId(r);
    if (!P || !rid) { setPairBadge("profile", null); return; }
    const name = (c && c.name) || r.name || live.NAME;
    const fn = (c && c.fn) || r.function || undefined;
    const key = comparisonKey("profileAt", {rid, state: P.b, fn});
    let got = VIEW.comparisons.get(key);
    if (!got) {
      // runAt answers null for "none" and a failed lookup alike, so only a found run's diff is kept
      let at = null;
      try { at = await KPair.runAt("profile", P.b, fn); } catch (e) { at = null; }
      if (!captureCurrent(capture)) return;
      let d = null;
      // B's profile is the one on screen: nothing to diff, as the Warp timeline and CUDA trace say of theirs
      if (at && at.run && at.run.run_id && at.run.run_id !== rid)
        d = await post("profile_diff", { name, run_id: rid, ref_run_id: at.run.run_id }, capture);
      if (!captureCurrent(capture)) return;
      got = { at, d };
      if (at && (at.run.run_id === rid || d && (d.ok === true || d.comparable === false)))
        cacheComparison(VIEW.comparisons, key, got);
    }
    finishRead(capture);
    const aIsB = !!(got.at && got.at.run && got.at.run.run_id === rid);
    const box = el.querySelector("#opProfVs");
    const now = pairB();
    if (!box || box.dataset.run !== rid || !now || box.dataset.pair !== now.b) return;
    const { at, d } = got;
    const head = box.querySelector("#opProfVsHead");
    const aSide = Object.assign({}, (d && d.current) || (aIsB && at.run) || { run_id: rid, created_at: r.created_at },
                                r.seeded ? { seeded: r.seeded } : {});
    const bTitle = at ? [at.run.run_id, at.run.created_at, "build " + (at.run.version_id || "?"),
                         "match: " + at.match].join(" · ") : "";
    if (head) head.innerHTML = vsSideHtml("a", "A", aSide) + ` vs ` +
      `<span class="op-vs-side b" title="${esc(bTitle)}"><b>B</b> ${esc(pairShort(P.b))}` +
      (at ? ` (run ${esc(vsWhen(at.run.created_at) || at.run.run_id)})` +
        (at.match === "probable" ? ` <span class="op-vs-prob" title="probably the same build">≈</span>` : "")
        : "") + `</span>` +
      ` <span class="op-vs-foot">&Delta; = A &minus; B</span>`;
    const body = box.querySelector("#opProfVsBody");
    if (body) body.innerHTML = !at
      ? `<div class="se-note op-vs-none op-vs-notrun">not run at ${esc(pairShort(P.b))}</div>`
      : aIsB
      ? `<div class="se-note">A is the profile at ${esc(pairName(P))}: the same profile on both sides, nothing to compare.</div>`
      : !d || !("comparable" in d)
      ? `<div class="se-note op-vs-none">${esc((d && d.error) || "server unreachable")}</div>`
      : d.ok !== true
      ? `<div class="se-note op-vs-none op-vs-refused">B's profile is not comparable: ${esc(ncuPairWhy(d))}</div>`
      : profileDiffHtml(d, { ref: "B", cur: "A" });
    setPairBadge("profile", Object.assign(aIsB ? { b: P.b, text: "=", cls: "same", title: "A is B's profile" }
      : ncuPairBadge(P, d, at), { a: rid }));
  }
  // B changed (picked, cleared, a look began or ended): the NCU block follows.
  function onProfilePair() {
    if (selectedResults.resuming) return;
    const P = pairB();
    for (const t of Object.keys(VIEW.PAIR_BADGE)) if (!P || VIEW.PAIR_BADGE[t].b !== P.b) delete VIEW.PAIR_BADGE[t];
    const box = profBody()?.querySelector("#opProfVs");
    if (box && (box.dataset.pair || "") !== (P ? P.b : "")) { forgetRead("profileCompare"); repaintNcuVs(); }
    else paintVsMode("ncu");
    paintTabs();
  }

  function ktVsHost() { return $("ktVs"); }
  function paintKtimeVs() {
    const host = ktVsHost();
    if (!host) return;
    const K = ktimeLive(), rid = CUR.ktimeRun;
    if (!K || !rid) {
      // no A: nothing pending may paint, and B goes with it
      host.innerHTML = ""; host.dataset.run = ""; forgetRead("ktimeCompare"); ktVsShowB(false);
      if (VIEW.PAIR.badge.ktime) { delete VIEW.PAIR.badge.ktime; paintTabs(); }
      paintVsMode("kt");
      return;
    }
    // with a state picked on the state bar, B is that state's capture (§1.2)
    const p = pairNow();
    const mk = VIEW.VS.mode.kt + "|" + (p ? p.b : "");
    if (host.dataset.run === rid && host.dataset.mode === mk) return;
    // a new A: the old B never stands under it, even while A's diff loads
    if (host.dataset.run !== rid) ktVsShowB(false);
    host.dataset.run = rid; host.dataset.mode = mk;
    paintVsMode("kt");
    host.innerHTML = VIEW.VS.mode.kt !== "previous" ? "" :
      `<div class="op-vs-bar"><span class="op-vs-head" id="ktVsHead"></span></div>` +
      `<div class="op-vs-body" id="ktVsBody"><div class="se-note op-vs-wait">${KElapsed.wait(p
        ? "finding the capture at " + esc(pairName(p)) + "…" : "finding the previous comparable capture…")}</div></div>`;
    if (VIEW.VS.mode.kt !== "previous") {
      ktVsShowB(false);
      if (VIEW.PAIR.badge.ktime) { delete VIEW.PAIR.badge.ktime; paintTabs(); }
    } else if (p) ktPairLoad(rid, p);
    else ktVsLoad(rid, VIEW.VS.pin.kt.get(rid) || null);
  }
  function ktPointRowHtml(p) {
    const dl = p.delta == null ? "—" : (p.delta > 0 ? "+" : "") + Math.round(p.delta).toLocaleString();
    const col = p.delta == null || p.delta === 0 ? "" : p.delta < 0 ? "good" : "bad";
    const pct = p.pct == null ? "" : (p.pct > 0 ? "+" : "") + p.pct.toFixed(1) + "%";
    const a = p.a || {}, b = p.b || {};
    const cy = (v) => v == null ? "—" : Math.round(v).toLocaleString();
    return `<tr data-pc="${esc(a.pc || "")}"><td>${esc(p.kind || "")}${p.metric === "span" ? " (span)" : ""}</td>` +
      `<td class="op-vs-sass" title="${esc((b.text && b.text !== a.text) ? "B: " + b.pc + " " + b.text : "")}">` +
      `<code>${esc(a.pc || "")}</code> ${esc(a.text || "")}</td>` +
      `<td class="n">${esc(cy(a.cycles))}</td><td class="n">${esc(cy(b.cycles))}</td>` +
      `<td class="n ${col}">${esc(dl)}</td><td class="n ${col}">${esc(pct)}</td></tr>`;
  }
  function ktimeGpuDifference(d) {
    if (!(d.differs || []).some(x => x.fact === "gpu_type" || x.fact === "device_name")) return null;
    const name = side => ResultGpu.name((side || {}).gpu_type, ((side || {}).gpu || {}).device_name) || "unknown GPU";
    return {a: name(d.a), b: name(d.b)};
  }
  // A diffed ktime_diff reply: headline, like-for-like caveat, top points and the pairing rule. Each side
  // measured on a changed kernel or an unverified build leads with its whole label, and a pair of two such kernels
  // reads ktime_diff's words (schedule_refusal) and no deltas. It calls no helper but ktimeGpuDifference and
  // ktPointRowHtml, since tests lift it with them alone.
  function ktDiffBodyHtml(d) {
    const labels = [["A", d.a], ["B", d.b]].filter(([, s]) => s && s.schedule_label).map(([side, s]) =>
      `<div class="se-note op-vs-sched"><span class="badge ${s.schedule === "force" ? "bad" : "warn"}">${side}</span> ` +
      `${esc(s.schedule_label)}</div>`).join("");
    const gpu = d.comparable === false && ktimeGpuDifference(d);
    if (gpu) return labels + `<div class="se-note op-vs-none op-vs-refused">` +
      esc(`B ran on ${gpu.b}, A on ${gpu.a}: not compared.`) + `</div>`;
    if (d.schedule_refusal) return labels + `<div class="se-note op-vs-none op-vs-refused">` +
      esc(d.schedule_refusal) + `</div>`;
    const caveat = d.comparable === true ? "" : `<div class="se-note" style="color:var(--warn)">` +
      esc(d.comparable === false ? "not like for like: " + (d.differs || []).map((x) =>
        `${x.fact} ${JSON.stringify(x.a)} vs ${JSON.stringify(x.b)}`).join(", ")
        : "can't tell if like for like: " + (d.unknown || []).join(", ") + " not recorded") + `</div>`;
    const pts = d.points || [];
    const top = pts.slice(0, 5), more = pts.slice(5);
    const table = (rows) => `<table class="se-runtab op-vs-table"><thead><tr><th>point</th><th>SASS (A)</th>` +
      `<th class="n">A cycles</th><th class="n">B cycles</th><th class="n">&Delta;</th><th class="n">&Delta;%</th></tr></thead>` +
      `<tbody>${rows.map(ktPointRowHtml).join("")}</tbody></table>`;
    const only = (d.only_a || []).length + (d.only_b || []).length;
    return labels + `<div class="op-vs-headline">${esc(d.headline || "")}</div>` + caveat +
      (pts.length ? table(top) : `<div class="se-note">no point has cycles on both sides</div>`) +
      (more.length ? `<details><summary>${more.length} more point(s)</summary>${table(more)}</details>` : "") +
      `<div class="op-vs-foot">paired by ${d.paired_by === "pc" ? "address (same build)" : "kind, instruction and order (another build)"}` +
      (only ? ` · ${(d.only_a || []).length} only in A, ${(d.only_b || []).length} only in B` : "") + `</div>`;
  }
  async function ktVsLoad(rid, refRun) {
    const capture = beginRead("ktimeCompare", {result: "ktime"});
    if (refRun) VIEW.VS.pin.kt.set(rid, refRun);
    const d = await comparison("ktime_diff", refRun ? {run_id: rid, ref_run_id: refRun} : {run_id: rid},
      capture, d => d && d.schema);
    if (!captureCurrent(capture)) return;
    finishRead(capture);
    const host = ktVsHost();
    if (!host || host.dataset.run !== rid || VIEW.VS.mode.kt !== "previous") return;
    const prevList = d.previous || comparisonOf("ktime_diff", {run_id: rid})?.previous || [];
    const b = d.b || null;
    // A first capture: "B none" says it, its tip says why; no second line under it.
    const first = !d.ok && d.code === "no_previous_comparable" && !prevList.length;
    const head = host.querySelector("#ktVsHead");
    if (head) head.innerHTML = vsSideHtml("a", "A", d.a || { run_id: rid }) + " vs " +
      (b ? vsSideHtml("b", "B", b, !!refRun) : `<span class="op-vs-side b"` +
        `${first ? ` title="${esc((d.error || "") + (pageHint(d) ? " · " + pageHint(d) : ""))}"` : ""}><b>B</b> none</span>`) +
      (b ? ` <span class="op-vs-foot">&Delta; = A &minus; B</span>` : "") +
      vsPickerHtml("ktVsPick", prevList, b && b.run_id, true) +
      (refRun ? ` <button type="button" class="op-vs-btn" id="ktVsClear" title="back to the run before A">✕</button>` : "") +
      (b ? ` <button type="button" class="op-vs-btn${VIEW.VS.ktShowB ? " on" : ""}" id="ktVsAB" data-setting="output.vsKtimeShowB" ` +
           `aria-pressed="${VIEW.VS.ktShowB}" title="draw B's timeline under A's (each on its own scale)">A | B timelines</button>` : "");
    const body = host.querySelector("#ktVsBody");
    if (body) {
      if (first) body.innerHTML = "";
      else if (!d.ok) body.innerHTML = `<div class="se-note op-vs-none">${esc(d.error || "no comparison")}` +
        (pageHint(d) ? ` · ${esc(pageHint(d))}` : "") +
        (prevList.length ? " · the earlier captures are listed under B with their reason" : "") + `</div>`;
      else body.innerHTML = ktDiffBodyHtml(d);
    }
    const pick = host.querySelector("#ktVsPick");
    if (pick) pick.onchange = () => { if (pick.value) ktVsLoad(rid, pick.value); };
    const clr = host.querySelector("#ktVsClear");
    if (clr) clr.onclick = () => { VIEW.VS.pin.kt.delete(rid); ktVsLoad(rid, null); };
    const ab = host.querySelector("#ktVsAB");
    // the pin as it is now: a B picked since this reply was drawn wins
    if (ab) ab.onclick = () => { VIEW.VS.ktShowB = !VIEW.VS.ktShowB; vsChanged(); ktVsLoad(rid, VIEW.VS.pin.kt.get(rid) || null); };
    ktVsShowB(VIEW.VS.ktShowB && !!(b && d.ok && d.comparable !== false), b && b.run_id, rid);
  }
  // B's timeline: one persistent second widget under A's that never claims the SASS gutter; `what` captions it.
  async function ktVsShowB(on, bRun, referenceRun, what) {
    const capture = beginRead("ktimeB", {result: "ktime"});
    const host = $("ktHostB"), cap = $("ktHostBCap");
    if (!host) return;
    host.hidden = !on;
    if (cap) cap.hidden = !on;
    // a hidden B keeps nothing, not even kept tips of the old one
    if (!on && VIEW.VS.ktB && VIEW.VS.ktBRun) { VIEW.VS.ktB.setData(null, {}); VIEW.VS.ktBRun = null; }
    if (!on || !bRun || !window.Ktimeline || !window.SassEdit || !SassEdit.fetchKtime) return;
    if (!VIEW.VS.ktB) VIEW.VS.ktB = Ktimeline.create({ hostEl: host, claimScreen: false, screen: () => false });
    // a B sent without its warps stays hidden behind its caption
    if (VIEW.VS.ktBRun === bRun) { if (VIEW.VS.ktBHeld) host.hidden = true; return; }
    VIEW.VS.ktBRun = bRun;
    VIEW.VS.ktBHeld = false;
    // the old B never stands under a new caption while the new one downloads
    VIEW.VS.ktB.setData(null,
      { loading: /* not a wait: the caption below carries this load's clock. */ "Loading B's capture…" });
    if (cap) cap.innerHTML = KElapsed.wait("<b>B</b> loading…", capture?.startedAt);
    const aName = (CUR.ktimeCtx && CUR.ktimeCtx.name) || live.NAME;
    const r = await SassEdit.fetchKtime(bRun, aName, {signal: capture.signal});
    if (!captureCurrent(capture)) return;
    finishRead(capture);
    if (referenceRun && (ktVsHost() || {}).dataset?.run !== referenceRun) { VIEW.VS.ktBRun = null; return; }
    const K = r && r.ok ? ktimeOf(r) : null;
    const when = esc(whenShort(r && r.created_at));
    // B sent without its warps is not drawn; an empty B would read as nothing fired.
    const W = K ? ktimeWithheldOf(r) : null;
    if (W) {
      VIEW.VS.ktB.setData(null, {});
      host.hidden = true;
      VIEW.VS.ktBHeld = true;
      if (cap) cap.innerHTML = `<b>B</b> ${when} · ${esc(what || "the earlier capture")}` +
        ` · not drawn: its per-warp records were not sent (${esc(ktimeWithheldCount(W))},` +
        ` over the ${esc(ktMB(W.limit))} a browser tab is given)`;
      return;
    }
    VIEW.VS.ktB.setData(K, { stored: 1, error: K ? null : ((r && r.error) || "B's capture could not be read") });
    if (cap) cap.innerHTML = `<b>B</b> ${when}` +
      ` · ${esc(what || "the earlier capture")}, drawn on its own scale · its rows are B's build`;
    if (VIEW.KT && VIEW.KT.timeBase && VIEW.VS.ktB.setTimeBase) VIEW.VS.ktB.setTimeBase(VIEW.KT.timeBase());
  }

  // Compare with a state on the Timing, Warp timeline and CUDA trace tabs (statepair.js KPair owns B; §1.2, §1.7,
  // §2.6): each compares with B's run at that state, exact before probable, via bench_ledger, ktime_diff or
  // trace_diff. No run says "not run at <B>"; an incomparable B is refused in words and A shows alone.
  function pairNow() {
    const P = window.KPair;
    const p = P && P.get ? P.get() : null;
    return p && p.b && p.target ? p : null;
  }
  function pairName(p) {
    const P = window.KPair;
    if (P && P.face) return P.face(p);         // statepair.js: one face for B
    const s = String(p.b).slice(0, 10);
    return p.implicit ? "working " + s : p.label === "reference" ? "reference " + s : s;
  }
  const pairArtifact = (p) => String(p.target || "").replace(/\.json$/, "");
  // B's usable runs of `kind` at p.b in try order (§2.6): exact newest first, then probable, at most PAIR_TRIES.
  const PAIR_TRIES = 20, PAIR_PAGE = 200;
  // `kinds`: one kind, or several read side by side and merged newest first (Timing: runs and bench pairs).
  async function pairRunsAt(p, kinds, fn, want) {
    const read = async (kind) => {
      // the page is wider than PAIR_TRIES since unusable rows are filtered after the read
      const body = { name: pairArtifact(p), kind, version_id: p.b, format: "json", limit: PAIR_PAGE };
      if (fn) body.function = fn;
      const t = await Panes.httpPost("api/runs", body);
      return (t && t.json && t.json.rows) || [];
    };
    const lists = await Promise.all([].concat(kinds).map(read));
    const when = (r) => Date.parse(r.created_at || "") || 0;
    const rows = [].concat(...lists).filter((r) => r && r.run_id && (!want || want(r)));
    if (lists.length > 1) rows.sort((x, y) => when(y) - when(x));
    return rows.filter((r) => r.state_match === "exact").concat(rows.filter((r) => r.state_match === "probable"))
      .slice(0, PAIR_TRIES).map((r) => ({ run: r, match: r.state_match }));
  }
  function pairTriedWords(n, what, p) {
    return n > 1 ? ` (${n} ${what} at ${pairName(p)} tried, none comparable)` : "";
  }
  function pairPct(v) {
    const a = Math.abs(v);
    return (v < 0 ? "−" : v > 0 ? "+" : "") + (a >= 10 ? a.toFixed(0) : a.toFixed(1)) + "%";
  }
  function pairBadgeHtml(t) {
    const g = VIEW.PAIR.badge[t];
    // a Timing card shut to its line says nothing on the tab either (timingpane.js paintTiming)
    if (!g || !pairNow() || (t === "timing" && VIEW.PAIR.tm.shut)) return "";
    return ` <span class="op-pairbadge op-pair-${g.cls || "same"}" title="${esc(g.tip || "")}">${esc(g.text)}</span>`;
  }
  // the Timing / Warp timeline / CUDA trace badges; the NCU tab's is setPairBadge
  function setResultPairBadge(t, text, cls, tip) {
    const was = JSON.stringify(VIEW.PAIR.badge[t] || null);
    if (text == null) delete VIEW.PAIR.badge[t];
    else VIEW.PAIR.badge[t] = { text, cls, tip };
    if (JSON.stringify(VIEW.PAIR.badge[t] || null) !== was) paintTabs();
  }
  function pairNotRunHtml(p, what) {
    return `<div class="se-note op-vs-none">not run at ${esc(pairName(p))}: ${esc(what)} ` +
      `To compare, look at that state, choose Work from here, then capture it there.</div>`;
  }
  function pairBSideNone(p, words) {
    return `<span class="op-vs-side b" title="${esc(p.b)}"><b>B</b> <span class="op-vs-state">` +
      `${esc(pairName(p))}</span> · ${esc(words)}</span>`;
  }

  async function ktPairLoad(rid, p) {
    const capture = beginRead("ktimeCompare", {result: "ktime"});
    const fn = (CUR.ktimeCtx && CUR.ktimeCtx.fn) || (ktimeLive() || {}).function || null;
    // B's captures are asked every time (a new one at B wins); the diff of two stored captures is kept
    const cands = await pairRunsAt(p, "ktime", fn, (r) => r.ok !== false);
    if (!captureCurrent(capture)) return;
    let hit = null, d = null, tried = 0;
    if (cands.length && cands[0].run.run_id === rid) hit = cands[0];      // A is B's capture
    else {
      let refused = null;
      for (const c of cands) {
        if (c.run.run_id === rid) continue;
        tried++;
        const x = await comparison("ktime_diff", {run_id: rid, ref_run_id: c.run.run_id},
          capture, x => x && x.schema);
        if (!captureCurrent(capture)) return;
        // the newest like-for-like capture at B (§2.6); the newest refused one speaks when none is.
        // "can't tell" which kernel it timed (unknown names the schedule) is passed over too
        const kernelUnknown = x && x.comparable === null && (x.unknown || []).includes("schedule");
        if (x && x.ok && x.comparable !== false && !kernelUnknown) { hit = c; d = x; break; }
        if (!refused) refused = { c, x };
      }
      if (!hit && refused) { hit = refused.c; d = refused.x; }
    }
    const host = ktVsHost();
    finishRead(capture);
    if (!host || host.dataset.run !== rid || VIEW.VS.mode.kt !== "previous") return;
    const head = host.querySelector("#ktVsHead"), body = host.querySelector("#ktVsBody");
    const aSide = (d && d.a) || { run_id: rid, created_at: (CUR.ktimeCtx || {}).created_at };
    const bSide = hit ? Object.assign({}, hit.run, (d && d.b) || {}, { match: hit.match }) : null;
    const refused = !!(d && d.ok && d.comparable === false);
    const drawB = !!(d && d.ok && !refused);
    if (head) head.innerHTML = vsSideHtml("a", "A", aSide) + " vs " +
      (bSide ? vsSideHtml("b", "B", bSide, false, pairName(p)) : pairBSideNone(p, "not run")) +
      ` <span class="op-vs-foot">&Delta; = A &minus; B</span>` +
      (drawB ? ` <button type="button" class="op-vs-btn${VIEW.VS.ktShowB ? " on" : ""}" id="ktVsAB" data-setting="output.vsKtimeShowB" ` +
               `aria-pressed="${VIEW.VS.ktShowB}" title="draw B's timeline under A's (each on its own scale)">A | B timelines</button>` : "");
    let badge = null;
    if (body) {
      if (!hit) {
        body.innerHTML = pairNotRunHtml(p, "no Warp timeline was captured at that state.");
        badge = ["—", "same", "no Warp timeline at " + p.b];
      } else if (hit.run.run_id === rid) {
        body.innerHTML = `<div class="se-note">A is the capture at ${esc(pairName(p))}: the same capture on both sides, nothing to compare.</div>`;
        badge = ["=", "same", "A is B's capture"];
      } else if (!d || !("ok" in d)) {
        body.innerHTML = `<div class="se-note op-vs-none">${esc((d && d.error) || "server unreachable")}</div>`;
      } else if (!d.ok) {
        // B's capture file was removed to save space: its row's headline stands
        body.innerHTML = `<div class="se-note op-vs-none">${esc(d.code === "capture_unreadable"
          ? "B's full capture was removed to save space; capture it again at that state to see the Δ"
          : d.error || "no comparison")}` + (pageHint(d) && d.code !== "capture_unreadable" ? ` · ${esc(pageHint(d))}` : "") +
          esc(pairTriedWords(tried, "captures", p)) + `</div>`;
        badge = ["?", "same", d.error || "no comparison"];
      } else if (refused && d.schedule_refusal && !ktimeGpuDifference(d)) {
        // two kernels' cycles: each side's label and ktime_diff's words, no deltas
        const more = pairTriedWords(tried, "captures", p);
        body.innerHTML = ktDiffBodyHtml(d) + (more ? `<div class="op-vs-foot">${esc(more.trim())}</div>` : "");
        badge = ["≠", "same", d.schedule_refusal];
      } else if (refused) {
        // §1.7 step 4: an incomparable B is said in words and A shows alone
        const gpu = ktimeGpuDifference(d);
        body.innerHTML = `<div class="se-note op-vs-none op-vs-refused">` + esc(gpu
          ? `B ran on ${gpu.b}, A on ${gpu.a}: not compared.`
          : "B's capture is not like for like: " + (d.differs || []).map((x) =>
            `${x.fact} ${JSON.stringify(x.b)} in B, ${JSON.stringify(x.a)} in A`).join("; ") + ". Not compared.") +
          esc(pairTriedWords(tried, "captures", p)) + `</div><div class="op-vs-foot">A Warp timeline compares only captures with the same grid, block, GPU, ` +
          `capture mode, inputs and timing settings.</div>`;
        badge = ["≠", "same", gpu ? "B ran on " + gpu.b + ": not compared" : "not like for like: not compared"];
      } else {
        body.innerHTML = ktDiffBodyHtml(d);
        const kc = d.kernel_cycles || {};
        if (typeof kc.pct === "number")
          badge = [pairPct(kc.pct), kc.pct < 0 ? "good" : kc.pct > 0 ? "bad" : "same",
                   "kernel cycles " + (kc.b != null ? Math.round(kc.b).toLocaleString() : "?") + " at B → " +
                   (kc.a != null ? Math.round(kc.a).toLocaleString() : "?") + " at A (Δ = A − B)"];
      }
    }
    setResultPairBadge("ktime", badge && badge[0], badge && badge[1], badge && badge[2]);
    const ab = host.querySelector("#ktVsAB");
    if (ab) ab.onclick = () => { VIEW.VS.ktShowB = !VIEW.VS.ktShowB; vsChanged(); ktPairLoad(rid, p); };
    ktVsShowB(VIEW.VS.ktShowB && drawB, bSide && bSide.run_id, rid, "the capture at " + pairName(p));
  }

  // timingpane.js asks on every paint; the compare loads once per (A, B).
  // A is the working state's own run: never one the reader shows from the Bench ledger, but the run it stands over.
  function timingA() {
    const shown = TIMING.storedShown(CUR);
    const st = shown && shown.picked ? TIMING.storedShown({ ...CUR, storedTiming: CUR.timingBack }) : shown;
    const r = st || (CUR.run && CUR.run.ok === true ? CUR.run : null);
    if (!r || !TIMING.runTimed(r)) return null;
    const lm = lookMeasured(r);
    return { rid: r.run_id || null, fn: st ? st.function : ((CUR.runCtx || {}).fn || r.function || null),
             created_at: r.created_at || null, version_id: r.version_id || null,
             ...(lm ? { measured_from: "look", measured_version_id: lm } : {}) };
  }
  // A's chip: its time and build, or "this run" named by the working state as the panes name it
  function timingASide(a) {
    if (a.created_at || a.version_id)
      return vsSideHtml("a", "A", { run_id: a.rid, created_at: a.created_at, version_id: a.version_id,
                                    measured_from: a.measured_from, measured_version_id: a.measured_version_id });
    const w = window.AppLive && AppLive.workingVersion ? AppLive.workingVersion() : null;
    return `<span class="op-vs-side a" title="${esc(a.rid || "")}"><b>A</b> this run` +
      (w ? ` · ${esc(shortVer(w))} (working)` : "") + `</span>`;
  }
  // A pair timed in one dispatch (benchpair.js) badges the tab with its own call.
  function pairedBadge(card) {
    const v = card && card.state === "ok" && card.d && card.d.vs;
    if (!v) return null;
    const called = ["FASTER", "SLOWER", "PARITY"].includes(v.call) && typeof v.delta_pct === "number";
    return called ? [pairPct(v.delta_pct), v.call === "FASTER" ? "good" : v.call === "SLOWER" ? "bad" : "same",
                     v.call + " in one dispatch (noise ±" + (v.noise_pct != null ? v.noise_pct.toFixed(1) : "?") +
                     "%, Δ = A − B)" + (v.call === "PARITY" && typeof v.tail_charge_us === "number"
                       ? ": the faster one is faster only without its own slow launches" : "")]
      : ["≠", "same", "no call in one dispatch: " + (v.why || "no call")];
  }
  function timingPair() {
    const p = pairNow();
    const a = p ? timingA() : null;
    if (!p || !a) {
      if (VIEW.PAIR.tm.key) { VIEW.PAIR.tm = { key: null }; setResultPairBadge("timing", null); }
      return null;
    }
    const key = p.b + "|" + (a.rid || "") + "|" + (a.fn || "");
    if (VIEW.PAIR.tm.key !== key) {
      VIEW.PAIR.tm = { startedAt: performance.now(), key, state: "wait", p, a, bName: pairName(p),
                  head: timingASide(a) +
                    " vs " + pairBSideNone(p, /* not a wait: an abbreviated value or static text. */ "…") };
      setResultPairBadge("timing", null);
      timingPairLoad(VIEW.PAIR.tm);
    }
    const T = VIEW.PAIR.tm, BP = window.KBenchPair;
    // B against the working copy in one dispatch (benchpair.js timeBoth), once it ran or is running
    const paired = BP && T.state === "ok" ? BP.stateCard(T) : null;
    if (paired !== null || T.paired) {
      // a pair that ran takes the card; a refused one leaves the door open, its reason beside it
      T.paired = paired && paired.state === "ok" ? paired : null;
      if (T.offerPair) T.offerPair = Object.assign({}, T.offerPair, { busy: !!(paired && paired.state === "wait"),
        refused: paired && paired.state === "refused" ? paired.why : null, why: offerWhy() });
      const g = pairedBadge(T.paired);
      if (g) setResultPairBadge("timing", ...g);
    } else if (T.offerPair) T.offerPair = Object.assign({}, T.offerPair, { why: offerWhy() });
    return T;
  }
  // Why the one-dispatch door is shut ("" when it is open): it times the working copy, never a look.
  // the gates "Time against…" has (benchpair.js doorWhy): a look, a pair or a run out, no GPU, a refused timed run
  function offerWhy() {
    const BP = window.KBenchPair;
    return BP && BP.doorWhy ? BP.doorWhy() : "not available here";
  }
  // vs refused a run because it is a bench pair (pair_run): its own call was judged in one dispatch. A pair of B's
  // state and this build is the answer; any other pair is not a time against yours.
  async function timingPairRun(T, c, capture) {
    const read = await ledgerPost({ name: pairArtifact(T.p), pair: c.run.run_id }, capture);
    if (read.pending) return { pending: read.pending };
    const p = (read && read.ok && read.pair) || null;
    if (!p) return { why: (read && read.error) || "the pair could not be read" };
    // both sides this kernel, one at B and one at A's own build (benchpair.js statePairSide)
    const BP = window.KBenchPair;
    const onScreen = BP && BP.statePairSide ? BP.statePairSide(p, T.a.fn, T.p.b, T.a.version_id) : null;
    if (onScreen) return { read, onScreen };
    const side = (s) => ((s || {}).function || "?") + ((s || {}).shape ? "@" + s.shape : "");
    return { why: `B's timed run ${String(c.run.run_id).slice(0, 11)} is a bench pair (${side(p.b)} against ` +
      `${side(p.a)} in one dispatch): its call is against that kernel, not your working copy` };
  }
  // bench_ledger through its one door (panes_base.js benchLedger): {pending: name} while that kernel's verify upgrade
  // holds the read, so the compare says "not yet" rather than the gate's words as an error
  async function ledgerPost(body, capture) {
    const t = await Panes.benchLedger(body, { signal: capture?.signal });
    if (t.pending) return { ok: false, pending: t.name };
    if (!t.sent) return { ok: false, error: "server unreachable" };
    return t.json || { ok: false, error: "malformed response (HTTP " + t.status + ")" };
  }
  // The compare a held read left waiting is loaded afresh once the upgrade lands.
  if (typeof document !== "undefined") document.addEventListener("kscope:ledger-ready", (ev) => {
    const T = VIEW.PAIR.tm, name = ev && ev.detail ? ev.detail.name : null;
    if (!T || !name || T.held !== name) return;
    VIEW.PAIR.tm = { key: null };
    paintTiming();
  });
  async function timingPairLoad(T) {
    const capture = beginRead("timingCompare", {result: "timing"});
    const done = (o) => {
      finishRead(capture);
      if (VIEW.PAIR.tm !== T) return;
      Object.assign(T, o);
      T.head = timingASide(T.a) +
        " vs " + (T.b ? vsSideHtml("b", "B", Object.assign({}, T.b, { match: T.match }), false, T.bName)
                      : pairBSideNone(T.p, T.state === "notrun" ? "not timed" : "—"));
      const v = T.d && T.d.vs, BP0 = window.KBenchPair;
      // two boards (or a bench pair at B) are what one dispatch answers: the card offers it (benchpair.js)
      T.offerPair = T.state === "ok" && v && v.call == null && (v.gpu === "other" || v.pair_run) &&
        !(BP0 && BP0.cpuOnly && BP0.cpuOnly()) ? { why: offerWhy() } : null;
      const BP = window.KBenchPair;
      const g = pairedBadge(BP && T.state === "ok" ? BP.stateCard(T) : null);
      setResultPairBadge("timing", ...(g || (T.state === "notrun" ? ["—", "same", "no timed run at " + T.p.b]
        : !v ? [null] : v.call == null ? ["≠", "same", v.why || "not compared"]
        : [pairPct(v.delta_pct), v.call === "FASTER" ? "good" : v.call === "SLOWER" ? "bad" : "same",
           v.call + " (noise ±" + (v.noise_pct != null ? v.noise_pct.toFixed(1) : "?") + "%, Δ = A − B)"])));
      paintTiming();
    };
    if (!T.a.rid) return done({ state: "error", why: "this timing was not stored, so it has nothing to compare with" });
    const held = (name) => done({ state: "wait", held: name, spin: false,
                                  waitWords: `Comparing once ${name}'s verify upgrade lands, which holds its timings.` });
    // A pair of B's state and A's own build, timed in one dispatch (benchpair.js), answers first when it made a call;
    // one with no call waits behind any run at B that gets a call, as a run with no call does.
    const BP = window.KBenchPair;
    let heldPair = null;
    const called = (sp) => ["FASTER", "SLOWER", "PARITY"].includes(((sp.read || {}).pair || {}).call);
    const adopt = (sp) => {
      BP.adoptStoredForState(T, sp.read, sp.onScreen);
      return done({ state: "ok", d: { ok: true, vs: { call: null, pair_run: true,
        why: "B and your working copy were timed in one dispatch" } } });
    };
    if (BP && BP.findStatePair) {
      const sp = await BP.findStatePair(T);
      if (!captureCurrent(capture)) return;
      if (VIEW.PAIR.tm !== T) return;
      if (sp && sp.pending) return held(sp.pending);
      if (sp && called(sp)) return adopt(sp);
      heldPair = sp;
    }
    // a timed run or a bench pair at B; a run that failed or timed nothing is no B
    const cands = await pairRunsAt(T.p, ["sassrun", "pair"], T.a.fn,
      (r) => typeof r.median_us === "number" && r.ok !== false);
    if (!captureCurrent(capture)) return;
    if (VIEW.PAIR.tm !== T) return;
    if (!cands.length) return heldPair ? adopt(heldPair) : done({ state: "notrun" });
    if (cands[0].run.run_id === T.a.rid) return done({ state: "same", b: cands[0].run, match: cands[0].match });
    // the newest timed run at B the ledger gives a call against A (§2.6); [B, A] reads as A − B
    let first = null, tried = 0;
    for (const c of cands) {
      if (c.run.run_id === T.a.rid) continue;
      tried++;
      const d = await ledgerPost({ name: pairArtifact(T.p), vs: [c.run.run_id, T.a.rid] }, capture);
      if (!captureCurrent(capture)) return;
      if (VIEW.PAIR.tm !== T) return;
      if (d.pending) return held(d.pending);
      let got = { state: d && d.ok && d.vs ? "ok" : "error", b: c.run, match: c.match, d,
                  why: d && !d.ok ? d.error || "server unreachable" : null };
      if (d && d.code === "pair_run") {
        const pr = await timingPairRun(T, c, capture);
        if (!captureCurrent(capture)) return;
        if (VIEW.PAIR.tm !== T) return;
        if (pr.pending) return held(pr.pending);
        if (pr.read) {
          const sp = { read: pr.read, onScreen: pr.onScreen };
          if (called(sp)) return adopt(sp);
          heldPair = heldPair || sp;
          continue;
        }
        got = { state: "ok", b: c.run, match: c.match, d: { ok: true, vs: { call: null, pair_run: true, why: pr.why } } };
      }
      if (got.state === "ok" && got.d.vs && got.d.vs.call != null) return done(got);
      if (!first) first = got;
    }
    if (heldPair && BP) return adopt(heldPair);
    if (first && first.state === "ok") first.d.vs.why = (first.d.vs.why || "the runs are not like for like") +
      pairTriedWords(tried, "timed runs", T.p);
    done(first);
  }

  function waveVsHost() { return $("waveVs"); }
  // A: the stored trace on screen (its catalog row, app.js updateWavePane), never one the reader picked in its Stored
  // runs, which is no trace the working state shows by default
  function waveA() {
    const t = CUR.trace;
    const pv = t && t.trace ? ((t.opts || {}).provenance || null) : null;
    return pv && pv.id && !pv.picked ? pv : null;
  }
  function paintWaveVs() {
    const host = waveVsHost();
    if (!host) return;
    const p = pairNow(), a = p ? waveA() : null;
    if (!p || !a) {
      host.innerHTML = ""; host.dataset.key = ""; forgetRead("traceCompare");
      setResultPairBadge("waveform", null);
      return;
    }
    const key = a.id + "|" + p.b;
    if (host.dataset.key === key && host.innerHTML) return;
    host.dataset.key = key;
    host.innerHTML = `<div class="op-vs-bar"><span class="op-vs-head" id="waveVsHead">` +
      vsSideHtml("a", "A", { run_id: a.id, created_at: a.created_at }) + " vs " + pairBSideNone(p, /* not a wait: an abbreviated value or static text. */ "…") +
      `</span></div><div class="op-vs-body" id="waveVsBody"><div class="se-note op-vs-wait">` +
      `${KElapsed.wait(`finding the CUDA trace at ${esc(pairName(p))}…`)}</div></div>`;
    wavePairLoad(key, p, a);
  }
  async function wavePairLoad(key, p, a) {
    const capture = beginRead("traceCompare", {result: "trace"});
    // B: the newest trace of this kernel stored for that state, of A's kind (plain, or the same block side)
    const t = await post("trace_list", { name: pairArtifact(p), function: a.kernel || undefined,
                                         kind: "trace", format: "json", limit: 1000 }, capture);
    if (!captureCurrent(capture)) return;
    const rows = ((t && t.ok && t.rows) || []).filter((r) => r && r.version_id === p.b &&
      (r.side || null) === (a.side || null)).slice(0, PAIR_TRIES);
    // the newest trace at B with A's inputs (§2.6: differing inputs give no verdict)
    let bRow = rows[0] || null, d = null, tried = 0;
    if (bRow && bRow.id !== a.id) {
      let first = null;
      for (const r of rows) {
        if (r.id === a.id) continue;
        tried++;
        // store:false keeps B out of A's overlay catalog
        const x = await comparison("trace_diff", {a: a.id, b: r.id, store: false}, capture, x => x && x.ok);
        if (!captureCurrent(capture)) return;
        if (!first) first = { r, x };
        if (x && x.ok && !String(x.verdict || "").startsWith("inputs differ")) { bRow = r; d = x; first = null; break; }
      }
      if (first) { bRow = first.r; d = first.x; }
    }
    const host = waveVsHost();
    finishRead(capture);
    if (!host || host.dataset.key !== key) return;
    const head = host.querySelector("#waveVsHead"), body = host.querySelector("#waveVsBody");
    if (head) head.innerHTML = vsSideHtml("a", "A", { run_id: a.id, created_at: a.created_at }) + " vs " +
      (bRow ? vsSideHtml("b", "B", { run_id: bRow.id, created_at: bRow.created_at, version_id: bRow.version_id },
                         false, pairName(p))
            : pairBSideNone(p, "not traced")) +
      (d && d.ok ? ` <span class="op-vs-foot">A's values against B's</span>` : "");
    let badge = null;
    if (!t || !t.ok) {
      body.innerHTML = `<div class="se-note op-vs-none">${esc((t && t.error) || "server unreachable")}</div>`;
    } else if (!bRow) {
      body.innerHTML = pairNotRunHtml(p, "no CUDA trace of this kernel was stored for that state.");
      badge = ["—", "same", "no CUDA trace at " + p.b];
    } else if (bRow.id === a.id) {
      body.innerHTML = `<div class="se-note">A is the trace at ${esc(pairName(p))}: the same trace on both sides.</div>`;
      badge = ["=", "same", "A is B's trace"];
    } else if (!d || !d.ok) {
      body.innerHTML = `<div class="se-note op-vs-none">${esc((d && d.error) || "server unreachable")}</div>`;
    } else {
      body.innerHTML = waveDiffBodyHtml(d, pairTriedWords(tried, "traces", p));
      const v = String(d.verdict || "");
      badge = v.startsWith("inputs differ") ? ["inputs differ", "same", "inputs differ: no verdict"]
        : v.startsWith("nothing paired") ? ["nothing paired", "same", v]
        : v.startsWith("nothing compared") ? ["nothing compared", "same", v]
        // the one verdict (trace.trace_verdict): only some values paired, all equal
        : d.outcome === "not_compared" ? ["not compared", "same", String(d.verdict_text || v)]
        // values, not a speed: equal is neutral, a difference amber
        : d.identical ? ["same", "same", v] : ["differs", "warn", v];
    }
    setResultPairBadge("waveform", badge && badge[0], badge && badge[1], badge && badge[2]);
  }
  // A trace_diff reply (a = A, b = B): the verdict and the first divergence, every number labelled.
  function waveDiffBodyHtml(d, tried) {
    const v = String(d.verdict || "");
    const fd = d.first_diff;
    const n = (x) => (typeof x === "number" ? x.toLocaleString() : "?");
    const counts = `${n(d.n_equal)} of ${n(d.n_compared)} values equal · ` +
      `${n(d.threads_diverged)} of ${n(d.threads_compared)} threads diverged`;
    const val = (x) => (x == null ? "—" : typeof x === "object" ? JSON.stringify(x) : String(x));
    let head;
    if (v.startsWith("inputs differ"))
      head = `<div class="op-vs-headline op-vs-none">inputs differ: no verdict</div>` +
        `<div class="se-note">A and B ran on different inputs, so their values are not compared.${esc(tried || "")}</div>`;
    else if (v.startsWith("nothing paired"))
      head = `<div class="op-vs-headline op-vs-none">nothing paired: no verdict</div>` +
        `<div class="se-note">No record of A has a partner in B: their sub-expressions do not pair, so no value was compared.</div>`;
    else if (v.startsWith("nothing compared"))
      head = `<div class="op-vs-headline op-vs-none">nothing compared: no verdict</div>` + (d.verdict_text
        ? `<div class="se-note">${esc(String(d.verdict_text).replace(/^not compared: /, ""))}.</div>`
        : `<div class="se-note">${n(d.n_paired)} records pair up, but each holds one raw word in one trace and ` +
          `typed values in the other, because one trace comes from an older version. Trace that one again.</div>`);
    else if (d.outcome === "not_compared")
      head = `<div class="op-vs-headline op-vs-none">not compared: no verdict</div>` +
        `<div class="se-note">${esc(String(d.verdict_text || v).replace(/^not compared: /, ""))}.</div>`;
    else if (d.identical)
      head = `<div class="op-vs-headline op-vs-same">A and B traced the same values` +
        (d.complete === false ? " (over the captured records only: a capture is partial)" : "") + `</div>`;
    else head = `<div class="op-vs-headline op-vs-differs">` +
      // a loop count, a one-sided firing or an EXIT differs with no value differing: say which
      (fd || !d.verdict_text ? "values differ" : esc(String(d.verdict_text).replace(/^differs: /, ""))) +
      (fd && fd.line != null ? ` · first at line ${esc(String(fd.line))}` : "") + `</div>`;
    const first = fd && !v.startsWith("inputs differ")
      ? `<div class="op-vs-cap">first divergence</div>` +
        `<table class="se-runtab op-vs-table op-vs-first"><thead><tr><th>line</th>` +
        `<th>source</th><th class="n">thread</th><th class="n">iteration</th><th class="n">A value</th>` +
        `<th class="n">B value</th></tr></thead><tbody><tr><td>${esc(val(fd.line))}</td>` +
        `<td class="op-vs-sass"><code>${esc(fd.text || "")}</code></td><td class="n">${esc(val(fd.tid))}</td>` +
        `<td class="n">${esc(val(fd.iter))}</td><td class="n bad">${esc(val(fd.a_value))}</td>` +
        `<td class="n">${esc(val(fd.b_value))}</td></tr></tbody></table>` : "";
    return head + first + `<div class="op-vs-foot">${esc(counts)}</div>` +
      (d.text ? `<details class="op-vs-text"><summary>the diff as text</summary><pre>${esc(d.text)}</pre></details>` : "");
  }

  // B changed: each tab redraws its compare; picking a state turns on the Warp timeline's side-by-side B.
  function onPair() {
    if (selectedResults.resuming) return;
    const p = pairNow();
    const was = VIEW.PAIR.last;
    if ((!p && !was) || (p && was && p.b === was.b && p.mode === was.mode)) return;
    ["ktimeCompare", "timingCompare", "traceCompare"].forEach(forgetRead);
    VIEW.PAIR.last = p ? { b: p.b, mode: p.mode } : null;
    if (p && (!was || was.b !== p.b || was.mode !== p.mode)) {
      VIEW.VS.ktShowB = p.mode === "side";
      if (!was || was.b !== p.b) VIEW.VS.mode.kt = "previous";
    }
    if (!was || !p || was.b !== p.b) {
      VIEW.PAIR.badge = {};
      VIEW.PAIR.tm = { key: null };
      ktVsShowB(false);
    }
    const kh = ktVsHost();
    if (kh) { kh.dataset.mode = ""; paintKtimeVs(); }
    paintTiming();
    const wh = waveVsHost();
    if (wh) { wh.innerHTML = ""; paintWaveVs(); }
    paintTabs();
  }

  window.OutputPaneProfile = { bind, profileLive, profBody, profileUnavailable, paintProfileTop,
      paintProfileEmpty, onProfileSubject, fmtDurNs, fmtPctTile, ncuCardHtml, noteStaleProfile, paintProfile,
      wireNcuVs, pairTabBadge, onProfilePair, ktVsHost, paintKtimeVs, pairBadgeHtml, timingPair, waveVsHost,
      paintWaveVs, onPair, vsPickerHtml, vsSideHtml, profileDiffHtml, syncAutoDl, paintProfileRuns, wireProfileRuns,
      markProfileOther, profileSolWork };
})();
