// Copyright (c) 2026 Aroun Demeure
"use strict";
// Execution pane busy line, live elapsed clock, and GPU-wait status chip.
// outputpane.js binds shared state and helpers through bind(h).
(function () {
  let $, CUR, esc, live, paintTiming, resultsHeld, reveal, selectedResults,
      settleHeldRun, settleResults, setVerdict, syncHeadUp, tabEl, workingResults;
  let busyTiming, ovFollowVerdict, paintTabs, pickTab, keptCardsHtml, revealResult;

  function bind(h) {
    ({ $, CUR, esc, live, paintTiming, resultsHeld, reveal, selectedResults,
       settleHeldRun, settleResults, setVerdict, syncHeadUp, tabEl, workingResults,
       busyTiming, ovFollowVerdict, paintTabs, pickTab, keptCardsHtml, revealResult } = h);
  }

  let VERDICT_BUSY = false;      // the verdict line shows a spinner right now
  let BUSY_SEQ = 0;              // the token of the showBusy that put it there
  let BUSY_T0 = 0;
  let BUSY_TICK = null;
  let BUSY_STAGE = "";           // the server's words, "" until it said some
  let BUSY_PROBE = false;
  let BUSY_PROBE_AT = 0;
  let BUSY_STATUS_READY = false;
  let BUSY_CLOCK_ID = null;
  let BUSY_KEY = null;           // the press the clock belongs to (busyInfo.press)
  let BUSY_AWAY = null;          // {link, press}: live [cancel] retained while a look hides the busy line
  let BUSY_WAIT = null;          // its row's gpu_wait once slow (Modal has given the run no GPU)
  let BUSY_WAIT_AT = 0;          // when the status read that said so landed (Date.now())
  let BUSY_TIMING_PAINTED = false;

  const fmtElapsed = (ms) => window.KElapsed?.format(ms) || "";
  const isBusy = () => VERDICT_BUSY;
  const busySeq = () => BUSY_SEQ;
  const setVerdictBusy = (v) => { VERDICT_BUSY = !!v; };
  const busyAway = () => BUSY_AWAY;
  const setBusyAway = (v) => { BUSY_AWAY = v; };
  const busyKey = () => BUSY_KEY;
  const setBusyTimingPainted = (v) => { BUSY_TIMING_PAINTED = !!v; };

  function busyRowOf(status, info) {
    const lanes = status && status.lanes;
    const rows = lanes && Array.isArray(lanes.pending) ? lanes.pending : [];
    if (!info) return null;
    const ops = info.op ? [info.op] : window.Panes?.operationPolicy?.()?.verb_ops?.[info.verb] || [];
    return rows.find(r => r?.stage && ops.includes(r.op) &&
      (info.req_id ? r.req_id === info.req_id : info.name && r.name === info.name)) || null;
  }

  function busyStageOf(status, info) {
    const lanes = status && status.lanes;
    const rows = lanes && Array.isArray(lanes.pending) ? lanes.pending : [];
    const row = busyRowOf(status, info);
    const parts = [];
    if (row) {
      const st = String(row.stage);
      const words = info.verb === "ktime" ? (row.progress?.stage || st.split(":")[0]) : st;
      if (words !== "running") parts.push(words);
    }
    const q = status && status.gpu_queue;
    const ents = q && q.shown !== false && Array.isArray(q.entries) ? q.entries : [];
    const ours = ents.filter(x => x && x.mine && (x.state === "waiting" || x.state === "running"));
    const e = ours.length === 1 && rows.length === 1 && rows[0] === row ? ours[0] : null;
    if (e && row && !row.gpu_wait && e.state === "waiting") {
      parts.push("waiting for " + (e.waiting_for || "a GPU slot"));
    }
    return parts.join(" · ");
  }

  function paintGpuWait(v) {
    const slot = v && v.querySelector(".op-gpuwait"), w = BUSY_WAIT;
    if (!slot) return;
    slot.hidden = !w;
    if (!w) return;
    if (slot.dataset.gpu !== String(w.gpu_type)) {
      slot.dataset.gpu = String(w.gpu_type);
      const gpu = w.gpu_type || "GPU", LP = window.LaunchPanel;
      let pinned = false;
      try { pinned = !!(LP && LP.paramsOf && LP.paramsOf("run").gpuHeld); } catch (e) { pinned = true; }
      slot.title = "Waiting since " + new Date((w.since || 0) * 1000).toLocaleTimeString() + " for " +
        (/^[AEFHILMNORSX]/i.test(gpu) ? "an " : "a ") + gpu +
        " on Modal: Modal may have none free. Cancel, or run it on another GPU." +
        (pinned ? " The plan pins this GPU: change its gpu row (Plan) to run elsewhere." : "");
      const others = !pinned && LP?.runOn && LP.busyInfo?.()?.press
        ? (window.Boundary?.gpus?.() || []).filter(g => g.selectable !== false && g.gpu_type !== w.gpu_type)
        : [];
      const iconHtml = window.KIcons
        ? KIcons.svg("hourglass", { size: 13 }).replace("<svg ", '<svg data-ks-key="gpuwait-icon" ')
        : "";
      const html = iconHtml +
        `<span class="op-gpuwait-gpu" data-ks-key="gpuwait-gpu">${esc(gpu)}</span>` +
        `<span class="op-gpuwait-secs" data-ks-key="gpuwait-secs" aria-hidden="true"></span>` +
        (others.length ? '<select class="op-gpuwait-run" data-ks-key="gpuwait-run" aria-label="run it on another GPU" data-ks-act="run-on">' +
          /* not a wait: an abbreviated value or static text. */ '<option value="" selected disabled>run on…</option>' +
          others.map(g => `<option value="${esc(g.gpu_type)}">${esc(g.gpu_type)}</option>`).join("") +
          "</select>" : "");
      if (window.KState && KState.patchHtml) {
        KState.patchHtml(slot, html, { holdRoot: slot, holdKey: "op-gpuwait-run" });
      } else {
        slot.innerHTML = html;
      }
    }
    const secs = slot.querySelector(".op-gpuwait-secs");
    if (secs) secs.textContent = fmtElapsed(w.waited_s * 1000 + performance.now() - BUSY_WAIT_AT);
  }

  function paintBusyMeta() {
    const v = $("opVerdict");
    const m = v && v.querySelector(".op-busy-meta");
    if (!m) return;
    const clock = m.querySelector(".op-busy-clock"), stage = m.querySelector(".op-busy-stage");
    if (clock) clock.textContent = fmtElapsed(performance.now() - BUSY_T0);
    if (stage && stage.textContent !== BUSY_STAGE) {
      stage.firstElementChild.textContent = BUSY_STAGE;
      stage.title = BUSY_STAGE;
      stage.hidden = !BUSY_STAGE;
    }
    paintGpuWait(v);
  }

  async function busyProbeRead(signal) {
    const get = url => fetch(url, { cache: "no-store", signal }).then(r => r.json());
    const [lanes, queue] = await Promise.all([get("api/lanes"), get("api/gpu_queue")]);
    return { lanes: lanes.lanes, gpu_queue: queue.gpu_queue };
  }

  function busyTick() {
    if (!VERDICT_BUSY && !resultsHeld()) {
      settleResults();
      BUSY_TICK(); BUSY_TICK = null; return;
    }
    const bt = busyTiming();
    if (bt !== BUSY_TIMING_PAINTED && paintTiming() !== false) BUSY_TIMING_PAINTED = bt;
    const info = window.LaunchPanel && LaunchPanel.busyInfo ? LaunchPanel.busyInfo() : null;
    const stSync = window.Panes && Panes.statusSync && Panes.statusSync();
    paintBusyMeta();
    if (!info || !stSync || BUSY_PROBE || performance.now() - BUSY_PROBE_AT < 1000 || performance.now() - BUSY_T0 < 1000) {
      return;
    }
    BUSY_PROBE = true; BUSY_PROBE_AT = performance.now();
    const seq = BUSY_SEQ;
    const ctl = typeof AbortController === "function" ? new AbortController() : null;
    const kill = ctl ? setTimeout(() => ctl.abort(), 5000) : null;
    busyProbeRead(ctl ? ctl.signal : undefined).then((st) => {
      if (!VERDICT_BUSY || seq !== BUSY_SEQ) return;
      BUSY_STAGE = busyStageOf(st, info);
      BUSY_STATUS_READY = true;
      const w = busyRowOf(st, info)?.gpu_wait;
      BUSY_WAIT = w && w.slow && Number.isFinite(w.waited_s) ? w : null;
      BUSY_WAIT_AT = performance.now();
      paintBusyMeta();
      if (window.KBusy) KBusy.update("exec", {});
    }, () => { if (VERDICT_BUSY && seq === BUSY_SEQ) paintBusyMeta(); })
      .finally(() => { BUSY_PROBE = false; if (kill) clearTimeout(kill); if (ctl) ctl.abort(); });
  }

  function busyOp(opts) {
    const bi = window.LaunchPanel && LaunchPanel.busyInfo ? (LaunchPanel.busyInfo() || {}) : {};
    const V = typeof LaunchRules !== "undefined" && LaunchRules.VERBS ? LaunchRules.VERBS : {};
    const agent = bi.actor === "agent" || !!(window.PairLoop && PairLoop.actorNow && PairLoop.actorNow() === "agent");
    return (agent ? "agent · " : "") + (opts?.op ? String(opts.op) : bi.verb ? (V[bi.verb] && V[bi.verb].label) || String(bi.verb) : "running");
  }

  function busyChip(opts) {
    if (!window.KBusy) return;
    KBusy.begin("exec", {
      op: busyOp(opts), t0: BUSY_T0, group: BUSY_T0, host: "#opVerdict", pane: "output",
      title: () => {
        const w = $("opVerdict") && $("opVerdict").querySelector(".op-busy-what");
        return [w ? w.textContent : "", BUSY_STAGE].filter(Boolean).join(" · ");
      },
      extra: (box) => {
        if (!box.querySelector(".op-gpuwait")) box.innerHTML = '<span class="op-gpuwait" hidden></span>';
        if (VERDICT_BUSY) paintGpuWait(box);
        else box.querySelector(".op-gpuwait").hidden = true;
      },
      alive: () => VERDICT_BUSY || !!(window.LaunchPanel && LaunchPanel.isBusy && LaunchPanel.isBusy()),
      away: awayCancel,
    });
  }

  function awayCancel() {
    const a = BUSY_AWAY;
    if (!a || VERDICT_BUSY || !live.LOOKV) return null;
    const bi = window.LaunchPanel?.busyInfo?.(), chain = window.LiveEdit?.queue?.press?.();
    return (bi && bi.press === a.press) || chain === a.press ? a.link : null;
  }

  function showBusy(html, opts) {
    const cancel = (window.LaunchPanel && LaunchPanel.cancelHtml)
      ? LaunchPanel.cancelHtml() : "";
    const pressedCancel = opts?.cancelId ? '<a href="#" class="ed-cancel lx-cancel" data-cid="' +
      esc(opts.cancelId) + '" data-ks-act="cancel-chain" title="stop this operation">cancel</a>' : "";
    const chainLink = $("opVerdict")?.querySelector("a.ed-cancel[data-cid]");
    const chainCancel = chainLink && (!opts?.cancelId || chainLink.dataset.cid === opts.cancelId)
      ? chainLink.outerHTML : "";
    const cid = /data-cid="([^"]+)"/.exec(String(html || ""));
    const key = opts?.cancelId || (cid ? cid[1] : null);
    const clockId = opts?.clock?.id;
    const sameClock = VERDICT_BUSY && ((clockId != null && clockId === BUSY_CLOCK_ID) ||
      (key != null && key === BUSY_KEY));
    if (!sameClock) {
      BUSY_T0 = opts?.clock?.startedAt ?? opts?.startedAt ?? performance.now();
      BUSY_STAGE = ""; BUSY_STATUS_READY = false; BUSY_WAIT = null;
      if (BUSY_TICK) { BUSY_TICK(); BUSY_TICK = null; }
    }
    BUSY_CLOCK_ID = sameClock ? BUSY_CLOCK_ID : clockId;
    BUSY_KEY = key;
    BUSY_AWAY = null;
    /* not a wait: default fallback passed to KElapsed.wait below */
    let what = html || "running…", own = "";
    if (/ed-cancel/.test(what)) {
      const t = document.createElement("span");
      KElapsed.show(t, what, false);
      t.querySelectorAll("a.ed-cancel").forEach((a) => { own += " " + a.outerHTML; a.remove(); });
      what = t.innerHTML;
    }
    const agent = window.PairLoop && PairLoop.actorNow && PairLoop.actorNow() === "agent";
    setVerdict((agent ? '<span class="op-busy-agent" title="The agent asked for this (its go request)">agent</span>' : "") +
      KElapsed.wait(what, BUSY_T0, {
        className: "op-busy-meta", labelClass: "op-busy-what",
        clockClass: "op-busy-clock", after: '<span class="op-busy-stage" hidden><span class="op-busy-pill"></span></span>',
      }) +
      '<span class="op-busy-cancel">' +
      (cancel || chainCancel || pressedCancel || own || '<span class="ed-cancel" aria-disabled="true">cancel</span>') + '</span>' +
      '<span class="op-gpuwait" hidden></span>', "result", "progress");
    VERDICT_BUSY = true;
    syncHeadUp();
    busyChip(opts);
    ovFollowVerdict();
    const token = ++BUSY_SEQ;
    live.selectedResults.verdict.busy = token;
    paintBusyMeta();
    if (!BUSY_TICK) BUSY_TICK = window.KElapsed?.subscribe(busyTick);
    reveal(); paintTabs();
    if (paintTiming() !== false) BUSY_TIMING_PAINTED = busyTiming();
    return token;
  }

  function clearBusy(html, token, opts) {
    if (token != null && token !== BUSY_SEQ) return false;
    if (live.LOOKV && token != null && workingResults.verdict?.busy === token) {
      workingResults.verdict = Object.assign({}, workingResults.verdict, {
        html: html || "", source: opts?.terminal ? "inlineSassError" : "progress", busy: null,
      });
      return true;
    }
    if (!VERDICT_BUSY && !opts?.refused && !(opts?.terminal && token != null) &&
        !(opts?.held && token != null && $("opVerdict")?.querySelector(".op-busy-meta"))) return false;
    setVerdict(html || "", "result", opts?.terminal ? "inlineSassError" : "progress");
    if (live.HELD_RUN) settleHeldRun();
    return true;
  }

  const busyToken = () => (VERDICT_BUSY ? BUSY_SEQ : null);

  function advanceBusy(html, token) {
    if (token == null || token !== busyToken()) return false;
    if (workingResults.pending.has("run")) return false;
    const what = $("opVerdict")?.querySelector(".op-busy-what");
    if (!what) return false;
    KElapsed.wait(html, BUSY_T0, { labelHost: what, clockHost: what.parentElement.querySelector(".op-busy-clock") });
    BUSY_STAGE = ""; BUSY_STATUS_READY = false;
    paintBusyMeta();
    return true;
  }

  function paintError(html) {
    live.CUR.error = html;
    const det = tabEl("details");
    if (det) det.innerHTML = keptCardsHtml() + html;
    setVerdict(html, "result", "error");
    revealResult(pickTab("error"));
  }

  window.OutputPaneBusy = {
    bind, busyRowOf, busyStageOf, paintBusyMeta, paintGpuWait, busyProbeRead, busyTick,
    busyOp, busyChip, awayCancel, showBusy, clearBusy, busyToken, advanceBusy, paintError,
    isBusy, busySeq, setVerdictBusy, busyAway, setBusyAway, busyKey, setBusyTimingPainted,
  };
})();
