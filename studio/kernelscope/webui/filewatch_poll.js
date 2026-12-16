// Copyright (c) 2026 Aroun Demeure
"use strict";
// FileWatch FS Access polling loop, adaptive interval timers, header eye button, and snapshot view.
(function () {
  let fw;
  function bind(h) { fw = h; }

  const FULL_MS = 250;
  let timerTicks = 0;
  let wakePoll = null;
  let blinkTimer = null;
  let faceSig = null;
  let tipSig = null;
  const PRIO_IDLE = "45", PRIO_WATCHING = "70";

  const sleep = (ms) => new Promise(r => setTimeout(r, ms));
  const nap = (ms) => new Promise(r => { const t = setTimeout(r, ms); wakePoll = () => { clearTimeout(t); r(); }; });
  function wake() { if (wakePoll) wakePoll(); }

  const EYE = '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" focusable="false" ' +
    'fill="none" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">' +
    '<path d="M1.5 8S3.9 3.5 8 3.5 14.5 8 14.5 8 12.1 12.5 8 12.5 1.5 8 1.5 8Z"/>' +
    '<circle cx="8" cy="8" r="2.1"/></svg>';

  function eyeIcon() {
    const k = window.KIcons;
    const s = k && typeof k.svg === "function" ? k.svg("eye") : null;
    return typeof s === "string" && s ? s : EYE;
  }

  function blink() {
    if (!fw.btn) return;
    fw.btn.dataset.blink = "1";
    clearTimeout(blinkTimer);
    blinkTimer = setTimeout(() => { if (fw.btn) delete fw.btn.dataset.blink; }, 1400);
  }

  async function pollNow(first) {
    while (fw.ticking) await new Promise(r => setTimeout(r, 20));
    await tick(first);
  }

  async function tick(first, timed) {
    if (fw.ticking) return;
    fw.ticking = true; fw.tickGen = fw.docGen;
    let still = false;
    try {
      const own = !!(first && first());
      if (!fw.paused && !fw.pairAttaching() && (own || (!fw.folderUnread() && !fw.resumeHolds()))) {
        const baselines = fw.restoreHolds() && !own;
        fw.runAfterAttach();
        fw.landPerson();
        const gen = fw.docGen, epoch = fw.pairEpoch();
        if (Date.now() - fw.writtenBackAt >= fw.WRITEBACK_MS) {
          fw.writtenBackAt = Date.now();
          await fw.writeBack(gen, false, true);
        }
        const live = (e) => gen === fw.docGen && !fw.paused && fw.entries.indexOf(e) >= 0;
        const guard = baselines && fw.restoreGranted;
        const rows = fw.entries.filter(e => e.src === "fs" && e.perm === "granted" && (!baselines || e.lastMod == null));
        const order = rows.filter(e => e.trigger).concat(rows.filter(e => !e.trigger));
        const every = Math.max(1, Math.round(FULL_MS / fw.intervalMs()));
        const skim = !!timed && every > 1 && (timerTicks++ % every) !== 0;
        const got = [], unseen = new Set();
        for (const e of order) {
          if (skim && !e.trigger && e.lastMod != null && !got.some(([x]) => x.trigger)) { unseen.add(e); continue; }
          let file;
          const n0 = e.backN || 0;
          try { file = await e.handle.getFile(); }
          catch (err) {
            if (live(e)) { e.missing = true; if (err?.name === "NotFoundError") e.refusedFirst = null; delete e.deferred; }
            continue;
          }
          if (!live(e)) break;
          e.missing = false;
          if (e.lastMod === file.lastModified && e.lastSize === file.size) continue;
          if (e.notUtf8 && e.notUtf8.mod === file.lastModified && e.notUtf8.size === file.size) continue;
          let text;
          try { text = await fw.utf8FileText(file, e.name); }
          catch (err) {
            if (err?.name === "SourceNotUtf8" && live(e)) fw.refuseNotUtf8(e, err.message, file);
            continue;
          }
          if (!live(e)) break;
          fw.utf8Again(e);
          got.push([e, file, text, n0]);
        }
        if (fw.pairAttaching() || fw.pairEpoch() !== epoch) return;
        still = skim && !got.length && !fw.entries.some(e => e.keptOut != null || e.attachText) && !fw.pending;
        let skipped = false;
        const land = ([e, file, text, n0]) => {
          if (!live(e)) return;
          if ((e.backN || 0) !== n0) { skipped = true; return; }
          if (e.writing != null && fw.norm(text) === e.writing) return;
          if (guard && e.trigger && !e.tab && window.PairLoop && PairLoop.isRequest && PairLoop.isRequest(text)) {
            if (!e.deferred) e.deferred = { text, mod: file.lastModified, size: file.size };
            return;
          }
          const d = e.deferred;
          const signal = !!d && !PairLoop.isRequest(text) && String(text).trim() !== "";
          if (signal && guard) return;
          delete e.deferred;
          if (d && !guard && window.PairLoop && PairLoop.isRequest(text) && (d.mod !== file.lastModified || d.size !== file.size)) {
            if (!fw.onDiskText(e, d.text, { first: true, mod: d.mod })) { e.deferred = d; return; }
            e.lastMod = d.mod; e.lastSize = d.size;
          } else if (signal) { e.lastMod = d.mod; e.lastSize = d.size; }
          e.crlf = (text.match(/\r\n/g) || []).length * 2 > (text.match(/\n/g) || []).length;
          if (!fw.onDiskText(e, text, { first: e.lastMod == null, mod: file.lastModified })) return;
          e.lastMod = file.lastModified; e.lastSize = file.size;
        };
        fw.inBatch(() => {
          fw.entries.forEach(e => {
            if (e.keptOut == null || e.held != null || !e.tab || !live(e) || unseen.has(e) || got.some(([x]) => x === e)) return;
            const mm = fw.modelFor(e.tab);
            if (mm && fw.norm(mm.model.getValue()) === e.keptOut) { e.lastApplied = e.keptOut; e.keptOut = null; }
            else fw.onDiskText(e, e.keptOut, { quiet: true, reoffer: true });
          });
          fw.entries.forEach(e => {
            if (e.src !== "serve" || e.trigger || !e.attachText || !live(e)) return;
            const w = e.attachText;
            e.attachText = null;
            fw.onDiskText(e, w.text, { first: w.first });
          });
          got.filter(([e]) => !e.trigger).forEach(land);
        });
        const trig = got.filter(([e]) => e.trigger);
        if (trig.length && !skipped) {
          const pg = fw.pauseGen;
          await fw.serveSynced();
          if (fw.paused || fw.pauseGen !== pg || fw.pairAttaching() || fw.pairEpoch() !== epoch) return;
          fw.inBatch(() => trig.forEach(land));
        }
        fw.drainNow();
      }
    } finally {
      fw.ticking = false;
      if (fw.PF.stopAsked() && !fw.unsaved().length) { fw.PF.stopCancel(); still = false; }
      if (!still) { markTabs(); paint(); }
    }
  }

  function startTimer() {
    stopTimer();
    // armed while paused too: tick() skips the poll then, and nothing re-arms the timer on Resume, so a timer
    // stopped here by a pause (a tab switch, a file pick, a new interval) would end the watch for good
    if (!fw.entries.some(e => e.src === "fs")) return;
    fw.timer = setInterval(() => tick(null, true), fw.intervalMs());
  }

  function stopTimer() {
    if (fw.timer) { clearInterval(fw.timer); fw.timer = null; }
  }

  function markTabs() {
    const watched = new Map();
    fw.entries.forEach(e => { if (e.tab) watched.set(e.tab, (watched.get(e.tab) || []).concat(e.name)); });
    document.querySelectorAll("#origTabs .file-tab[data-file]").forEach(b => {
      const names = watched.get(b.dataset.file);
      b.classList.toggle("ft-watch", !!names);
      const w = names ? names.join(", ") : null;
      if (w !== null && b.dataset.watch !== w) b.dataset.watch = w;
      else if (w === null && "watch" in b.dataset) delete b.dataset.watch;
    });
  }

  function snapshot() {
    const heldNow = (e) => {
      const h = !e.tab && e.tabHeld && e.tabHeld.tab ? fw.holdersOf(e.tabHeld.tab, e)[0] : null;
      return h ? { tab: e.tabHeld.tab, by: fw.heldBy(h) } : null;
    };
    const rows = fw.entries.map(e => Object.assign({}, e, { tabHeld: heldNow(e) }, fw.goPaused(e) ? {
      pausedGo: true,
      goChangedAt: e.goChanged && e.goChanged.pair === fw.pair ? e.goChanged.at : null,
    } : {}));
    const al = fw.attention(rows, fw.warn, fw.result, fw.pair, fw.wbConflicts);
    if (fw.folderRefused && fw.folderRefused.gen === fw.docGen)
      al.push({ kind: "folder", text: "Agent folder not attached: " + fw.folderRefused.why });
    const ask = fw.FS.getAsk();
    if (ask && ask.gen === fw.docGen && ask.differ.length)
      al.unshift({ kind: "save", text: fw.saveAskText(ask.dir.name, ask.differ) });
    const left = fw.PF.stopAsked() ? fw.unsaved() : [];
    if (left.length)
      al.unshift({ kind: "stop", text: `Your edits to ${left.join(", ")} are not in the folder. Stopping keeps them only here.` });
    const n = fw.entries.length;
    return { n, al, f: fw.face({ n, paused: fw.paused, attention: al.length > 0 }) };
  }

  function paint() {
    if (!fw.btn) return;
    const s = snapshot();
    const sig = s.f.state + "|" + s.f.label;
    if (sig !== faceSig) {
      faceSig = sig;
      fw.btn.dataset.state = s.f.state;
      if (fw.lbl) fw.lbl.textContent = s.f.label;
      fw.btn.setAttribute("aria-label", s.n
        ? `Watch files: ${s.f.label}, ${s.f.state === "paused" ? "paused" : s.f.state === "warn" ? "needs attention" : "watching"}`
        : "Watch files");
      const slot = fw.btn.closest("[data-tb-id]");
      const want = s.n ? PRIO_WATCHING : PRIO_IDLE;
      if (slot && slot.getAttribute("data-tb-prio") !== want) {
        slot.setAttribute("data-tb-prio", want);
        const tb = window.KToolbar && KToolbar.get("src");
        if (tb) tb.relayout();
      }
    }
    const open = !!(fw.popover && fw.popover.isOpen());
    const t = open ? null
      : fw.tip({ names: fw.entries.map(e => e.name), paused: fw.paused, lastChangeAt: fw.lastChangeAt, alerts: s.al,
                 trigger: (fw.triggerRow() || {}).name || null });
    if (t !== tipSig) {
      tipSig = t;
      if (t == null) { fw.btn.removeAttribute("title"); fw.btn.removeAttribute("data-kstip"); }
      else fw.btn.title = t;
      fw.btn.dataset.tip = s.n ? "info" : "help";
    }
    if (open) fw.popover.paint(s);
  }

  function popoverView() {
    const ask = fw.FS.getAsk();
    return {
      entries: fw.entries, paused: fw.paused, pending: fw.pending, lastChangeAt: fw.lastChangeAt,
      result: fw.result, pair: fw.pair, folderBusy: fw.PF.pickUnderWay(), status: fw.API_STATUS,
      supported: fw.SUPPORTED, dirOk: fw.DIR_OK, saveOk: fw.SAVE_OK, saveCount: fw.FS.saveCount(),
      tabPaths: fw.tabPaths(), loop: fw.loop(),
      askName: ask && ask.kind === "pair" && ask.gen === fw.docGen ? ask.dir.name : null,
    };
  }

  function mount(popoverActs) {
    fw.host = window.Panes && Panes.ensureEl ? Panes.ensureEl("srcWatch", "#srcHdrCtl", "span") : null;
    if (!fw.host) return false;
    fw.host.classList.add("fw-ctl");
    fw.host.innerHTML =
      '<button type="button" class="fw-btn" id="fwBtn" data-state="idle" ' +
        'aria-haspopup="dialog" aria-expanded="false" aria-controls="fwMenu" aria-label="Watch files">' +
        '<span class="fw-ico" aria-hidden="true">' + eyeIcon() + '<span class="fw-dot"></span></span>' +
        '<span class="fw-lbl">watch</span></button>';
    fw.btn = fw.host.querySelector("#fwBtn");
    fw.lbl = fw.host.querySelector(".fw-lbl");
    if (!fw.btn) return false;
    fw.popover = window.FileWatchPopover.create({
      host: fw.host, btn: fw.btn, view: popoverView, logic: fw.logic,
      goPaused: fw.goPaused, paint, act: popoverActs,
    });
    if (window.KSettings) {
      KSettings.on("watch.intervalMs", () => { if (fw.timer) startTimer(); });
      ["edit.autoRecompile", "edit.idleSeconds", "edit.then", "watch.immediate", "watch.conflict", "perf.steps"]
        .forEach(id => KSettings.on(id, () => { fw.drainNow(); paint(); }));
      KSettings.on("watch.conflict", () => { fw.landKept(); paint(); });
      ["pair.agent", "pair.allow", "pair.mode"].forEach(id => KSettings.on(id, () => { paint(); }));
    }
    document.addEventListener("kscope:subject", () => { fw.loadForDoc(); });
    document.addEventListener("kscope:human-edits", () => { paint(); });
    document.addEventListener("visibilitychange", () => {
      if (!fw.timer) return;
      startTimer();
      if (!document.hidden) tick();
    });
    document.addEventListener("kscope:loop", (ev) => { fw.writeResult(ev.detail); fw.PF.refreshManifest(); });
    if (fw.LE() && LiveEdit.onDirty) LiveEdit.onDirty(() => { markTabs(); });
    paint();
    if (window.KToolbar && KToolbar.get) { const tb = KToolbar.get("src"); if (tb && tb.relayout) tb.relayout(); }
    return true;
  }

  async function boot(popoverActs) {
    if (!document.getElementById("srcHdrCtl")) return;
    if (!mount(popoverActs)) return;
    await fw.probeStatus();
    paint();
    if (window.SrcView && SrcView.onReady) SrcView.onReady(() => { fw.loadForDoc(); });
  }

  window.FileWatchPoll = {
    bind, sleep, nap, wake, pollNow, tick, startTimer, stopTimer,
    markTabs, eyeIcon, blink, snapshot, paint, popoverView, mount, boot,
    clearWake: () => { wakePoll = null; },
  };
})();
