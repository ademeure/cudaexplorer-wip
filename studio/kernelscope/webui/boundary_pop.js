// Copyright (c) 2026 Aroun Demeure
"use strict";
// Execution-boundary popover, Runs-on selector, live GPU queue/warm pool polling, and stop confirmation.
// Uses KState.patchHtml + KHold + KState.delegate to preserve DOM identity and open controls across 3 s ticks.
(function () {
  let B, CAT, esc;

  function bind(h) {
    B = h;
    CAT = h.CAT;
    esc = h.esc;
  }

  const POP_EL = typeof document === "object" ? document.getElementById("bndPop") : null;
  let chipBtn = null;
  let POP = null;
  let REFOCUS = null;

  let LIVE_Q = null;
  const LIVE_HTML = new WeakMap();
  let LIVE_W = null;
  let LIVE_W_AT = 0;
  let liveTimer = null;
  const LIVE = typeof Panes === "object" && Panes.latest ? Panes.latest() : { now: () => ({ live: () => true }), cancel() {} };
  let Q_OUT = false, W_OUT = false;
  let Q_READ = "api/gpu_queue";
  let OWN_Q_FRESH = false, OWN_Q_SINCE = 0;
  let LIVE_RESTING = false;
  let Q_OFFERED = false;
  let Q_KEPT = false;
  let Q_ALL = false;
  let STOP = null;
  let STOP_AT = { at: null, start: 0, settled: false };
  let RUNS_CHAIN = Promise.resolve();
  const RUNS_STEP_MS = 15000;
  let RUNS_STEP = 0;

  const giveUpAfter = (ms) => (typeof AbortSignal !== "undefined" && AbortSignal.timeout ? AbortSignal.timeout(ms) : undefined);
  const pollOpts = (poll, ms) => Object.assign({ cache: "no-store", signal: giveUpAfter(ms) },
                                               poll ? { headers: { "X-KScope-Poll": "1" } } : {});
  const RESTING_HTML = '<span class="bp-v bp-dim" title="Your workspace\'s serve is stopped while nobody uses it, ' +
    'and starts again at your next action.">resting</span>';

  const Q_GONE = new Set();
  const Q_STOPPING = new Set();
  const Q_BUSY = new Set();
  const Q_ERR = new Map();
  const L_BUSY = new Set();
  const OWN_TOOL = { profile_cubin: "profile" };
  const STOP_POLL_MS = 3000, STOP_SHOW_S = 30, STOP_ARM_MS = 500;
  const STOP_TIP = "Stop this GPU's warm containers now. A warm GPU is billed for every second it stays up.";
  const STOP_ASKED = "A stop was asked for this GPU's warm containers.";

  const namesWhole = (h) => h.replace(/\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b/g, '<span class="bp-gpu">$&</span>');
  const gpuSpan = (gt) => `<span class="bp-gpu">${esc(B.gpuName(gt) || gt)}</span>`;
  const waitingHtml = (gt) => "no free " + (gt ? gpuSpan(gt) : "GPU") + " yet";
  const aboutOther = (r) => !!r && r.boundary !== undefined && (r.boundary || null) !== (B.DEFAULT_B || null);
  const linesOf = (q) => (q && Array.isArray(q.line) ? q.line.filter(Boolean) : []);
  const plainWords = (t) => CAT.plainWords(t);
  const secs = (ms) => CAT.secsText(ms);

  function ensureChip() {
    if (chipBtn && chipBtn.isConnected) return chipBtn;
    chipBtn = document.createElement("button");
    chipBtn.type = "button";
    chipBtn.id = "bndChip";
    B.CHIP_HOST.textContent = "";
    B.CHIP_HOST.appendChild(chipBtn);
    if (POP_EL && window.KChrome && KChrome.pop) {
      chipBtn.setAttribute("aria-haspopup", "dialog");
      POP = KChrome.pop(chipBtn, POP_EL, {
        align: "end",
        onOpen: () => { paintPop(); liveOpen(); B.readKeepWarm(); },
        onClose: liveClose,
      });
    } else {
      chipBtn.onclick = B.reprobe;
    }
    return chipBtn;
  }

  function chipFaceHtml(s) {
    const chev = window.KIcons ? KIcons.svg("chevron", { size: 12 }) : "";
    if (s.buildFor != null)
      return '<span class="bnd-dot" aria-hidden="true"></span><span class="bnd-bf-k">Build for</span> ' +
        `<span class="bnd-gpu">${esc(s.buildFor)}</span>` + (POP ? chev : "");
    return '<span class="bnd-dot" aria-hidden="true"></span>' +
      (s.face != null
        ? `<span class="bnd-gpu">${esc(s.face)}</span>`
        : `<span class="bnd-gpu bnd-name">${esc(s.gpu)}</span>` +
          (s.arch ? ` <span class="bnd-arch">${esc(s.arch)}</span>` : "") +
          (s.where ? ` <span class="bnd-where">${esc(s.where)}</span>` : "")) +
      (POP ? chev : "");
  }

  function keepFocus(root, paint) {
    const a = document.activeElement;
    const inRoot = a && a !== document.body && a.id && root && root.contains(a);
    const id = inRoot ? a.id : (REFOCUS && (!a || a === document.body) ? REFOCUS : null);
    REFOCUS = null;
    let range = null;
    if (inRoot && typeof a.selectionStart === "number") {
      try { range = [a.selectionStart, a.selectionEnd, a.selectionDirection]; } catch (e) { /* none */ }
    }
    paint();
    if (!id) return;
    const b = document.getElementById(id);
    if (!b || b === document.activeElement || !root.contains(b) || b.disabled) return;
    b.focus({ preventScroll: true });
    if (range && typeof b.setSelectionRange === "function") {
      try { b.setSelectionRange(range[0], range[1], range[2]); } catch (e) { /* none */ }
    }
  }

  function holdFocus(el) {
    if (el && el.id && document.activeElement === el) REFOCUS = el.id;
  }

  function paintSassLine() {
    const el = document.getElementById("bndPopSass");
    if (!el) return;
    const a = window.AppLive && AppLive.arch ? B.canonArch(AppLive.arch()) : null;
    const nb = a ? B.nextBuild(a) : null;
    const other = !!(nb && nb.arch && nb.arch !== a);
    el.hidden = !other;
    el.innerHTML = other ? `<span class="bp-k">SASS</span><span class="bp-v">${esc(a)} ` +
      `<span class="bp-dim">· next build ${esc(nb.arch)}</span></span>` : "";
    const t = other ? `The SASS on screen was compiled for ${a}. The next build targets ${nb.arch}` +
      (nb.gpu ? ` (${B.gpuName(nb.gpu)})` : "") + ` and replaces it; nothing needs changing.` : "";
    if (el.hasAttribute("data-kstip")) { if (t) el.setAttribute("data-kstip", t); else el.removeAttribute("data-kstip"); }
    if (t && !el.hasAttribute("data-kstip")) el.title = t;
    else el.removeAttribute("title");
  }

  function ownErrHtml(err) {
    return `<span class="kbx-headerr" role="status">${esc(err.text)}` + err.buttons.map((b) =>
      ` <button type="button" class="bp-link kbx-act" data-act="${esc(b.act)}">${esc(b.label)}</button>`).join("") +
      `</span>`;
  }

  function paintRunsOn(kv) {
    const el = document.getElementById("bndRunsOn");
    if (!el) return;
    const own = !!(kv && kv.offered), co = B.compileOnlyOffered();
    const show = own || co;
    el.hidden = !show;
    if (!show) { el.innerHTML = ""; return; }
    const on = !!B.OWN && !B.COMPILE_ONLY;
    const btn = (id, v, label, pressed) => `<button type="button" id="${id}" class="kbx-opt" data-ks-act="runs-on" ` +
      `data-runs-on="${v}" aria-pressed="${pressed}">${esc(label)}</button>`;
    const html = `<div class="bp-row" data-ks-key="runs-on-row"><span class="bp-k">Runs on</span><span class="bp-v kbx-pick" role="group" ` +
      `aria-label="Runs on" data-not-setting="whose GPU, and whose bill, runs the jobs: the person's own choice">` +
      btn("bndRunsServer", "server", B.includedGpu(), !on && !B.COMPILE_ONLY) +
      (own ? btn("bndRunsOwn", "own", "Your Modal GPU", on) : "") +
      (co ? btn("bndRunsCompile", "compile", "Compile only", !!B.COMPILE_ONLY) : "") +
      `</span></div>` +
      (B.RUNS_ON_NOTE ? `<div class="bp-row" data-ks-key="runs-on-note"><span class="bp-k"></span><span class="bp-v bp-note" id="bndRunsNote" ` +
        `role="status">${esc(B.RUNS_ON_NOTE)}</span></div>` : "");
    if (window.KState && KState.patchHtml) {
      KState.patchHtml(el, html, { holdRoot: el, holdKey: "bndRunsOn" });
    } else {
      el.innerHTML = html;
    }
    if (!el.__ksRunsWired) {
      el.__ksRunsWired = true;
      const fire = (b) => {
        const v = b.dataset.runsOn, id = b.id;
        RUNS_CHAIN = RUNS_CHAIN.then(() => runsOnStep(v, id)).catch((err) => console.error("Runs on:", err));
      };
      if (window.KState && KState.delegate) {
        KState.delegate(el, { "runs-on": (target) => fire(target) });
      } else {
        el.onclick = (e) => {
          const b = e.target.closest && e.target.closest("[data-runs-on]");
          if (b) fire(b);
        };
      }
    }
  }

  function runsOnStep(v, id) {
    const step = ++RUNS_STEP;
    let t;
    const late = new Promise((r) => { t = setTimeout(r, RUNS_STEP_MS); });
    const b = document.getElementById(id);
    return Promise.race([runsOn(v, b, step), late]).finally(() => clearTimeout(t));
  }

  async function runsOn(v, b, step) {
    const current = () => step === RUNS_STEP;
    if (v === "compile") {
      if (B.COMPILE_ONLY) return;
      await B.setCompileOnly(B.pickArch(), b);
      if (current() && B.COMPILE_ONLY && B.OWN && window.KboxLink) KboxLink.choose("server");
      return;
    }
    if (B.COMPILE_ONLY) await B.setCompileOnly("", b);
    if (!current() || B.COMPILE_ONLY) return;
    if (B.RUNS_ON_NOTE) { B.RUNS_ON_NOTE = ""; B.renderCtl(); }
    if (window.KboxLink && (v === "own") !== !!B.OWN) KboxLink.choose(v);
  }

  function paintOwnHead(head, kv) {
    const pending = kv.phase === "linking" || kv.phase === "linked";
    const sub = kv.err ? "" : !kv.linked ? "not connected" : pending ? "asking your KernelBox" : "connected";
    const cls = kv.err || !kv.linked ? "bnd-warn" : pending ? "bnd-off" : "bnd-ok";
    const rp = window.KIcons ? KIcons.svg("refresh", { size: 14 }) : "↻";
    head.innerHTML = `<span class="bnd-dot ${cls}" aria-hidden="true"></span>` +
      `<span class="bp-headtxt"><span class="bp-title">Your Modal GPU</span>` +
      (sub ? `<span class="bp-sub">${esc(sub)}</span>` : "") + (kv.err ? ownErrHtml(kv.err) : "") + `</span>` +
      `<button type="button" class="bp-iconbtn${pending ? " bp-spin" : ""}" id="bndReprobe" ` +
      `aria-label="Ask your KernelBox again" title="Ask your KernelBox again" data-tip="help">${rp}</button>`;
    head.className = "bp-head " + cls;
    document.getElementById("bndReprobe").onclick = () => {
      KboxLink.refresh();
      LIVE_W_AT = 0;
      if (POP && POP.isOpen()) warmTick();
    };
  }

  function paintPop() {
    if (!POP_EL) return;
    if (B.CPU) { paintCpuPop(); return; }
    const s = B.chipState();
    const kv = B.ownView();
    paintRunsOn(kv);
    const head = document.getElementById("bndPopHead");
    if (head && B.OWN && kv) paintOwnHead(head, kv);
    else if (head) {
      const where = B.effectiveBoundary();
      const b = where ? B.findBoundary(where) : null;
      const pending = s.cls === "bnd-off";
      const title = pending ? (where ? "Probing " + where + "…" : "Probing…")
        : s.cls === "bnd-co" ? "Compile only · " + B.COMPILE_ONLY
        : s.cls === "bnd-ok" ? (s.where || "KernelBox MCP")
        : s.cls === "bnd-none" ? "No GPU here"
        : "Boundary unreachable";
      const sub = s.cls === "bnd-co" ? "builds and SASS only"
        : s.cls === "bnd-ok"
        ? "reachable" + (b && b.label ? " · " + b.label : B.PROBE && B.PROBE.endpoint ? " · " + B.PROBE.endpoint : "")
        : s.cls === "bnd-off" ? "asking the KernelBox MCP server"
        : s.cls === "bnd-none" ? "recorded results stay readable"
        : (B.PROBE && B.PROBE.stage ? "stage: " + B.PROBE.stage : "no KernelBox MCP boundary");
      const rp = window.KIcons ? KIcons.svg("refresh", { size: 14 }) : "↻";
      head.innerHTML =
        `<span class="bnd-dot ${s.cls}" aria-hidden="true"></span>` +
        `<span class="bp-headtxt"><span class="bp-title">${pending ? KElapsed.wait(esc(title), B.probeStartedAt) : esc(title)}</span>` +
        `<span class="bp-sub" title="${esc(s.cls === "bnd-co" ? sub + " — nothing runs on a GPU" : sub)}">${esc(sub)}</span></span>` +
        `<button type="button" class="bp-iconbtn${B.probing ? " bp-spin" : ""}" id="bndReprobe" ` +
        `aria-label="Re-probe the boundary" title="Re-probe the boundary now" data-tip="help">${rp}</button>`;
      if (kv && kv.err && kv.offered && (kv.err.code === "no_setup" || kv.err.code === "storage"))
        head.querySelector(".bp-headtxt").insertAdjacentHTML("beforeend", ownErrHtml(kv.err));
      head.className = "bp-head " + s.cls;
      document.getElementById("bndReprobe").onclick = B.reprobe;
    }
    if (head && !head.onclick) head.onclick = (e) => {
      const b = e.target.closest && e.target.closest(".kbx-act");
      if (b && window.KboxLink) KboxLink.act(b.dataset.act, b);
    };
    const hint = document.getElementById("bndPopHint");
    if (hint) {
      const bad = !B.OWN && (s.cls === "bnd-none" || s.cls === "bnd-warn");
      const { err, h, how } = B.popWhy();
      hint.hidden = !bad || !(err || h || how);
      const was = hint.querySelector("details");
      const hintBody = hint.hidden ? "" :
        `<details class="bp-why" data-ks-key="pop-why"${was && was.open ? " open" : ""}><summary id="bndPopWhy">` +
        (!(h || how) ? "why" : how || s.cls === "bnd-none" ? "why, and how to connect a GPU" : "why, and what to try") +
        `</summary><div class="bp-why-body">` +
        esc(err) + (h ? (err ? "\n\n" : "") + "<b>hint</b> " + esc(h) : "") +
        (how ? ((err || h) ? "\n\n" : "") + "<b>to connect a GPU</b> " + esc(how) : "") + `</div></details>`;
      if (window.KState && KState.patchHtml) KState.patchHtml(hint, hintBody, { holdRoot: hint, holdKey: "bndPopHint" });
      else hint.innerHTML = hintBody;
    }
    paintSassLine();
    const set = document.getElementById("bndPopSettings");
    if (set && !set.onclick)
      set.onclick = () => { if (POP) POP.close(true); if (window.KSettingsDialog) KSettingsDialog.open("server"); };
    paintLive();
  }

  function paintCpuPop() {
    const head = document.getElementById("bndPopHead");
    if (head) {
      head.className = "bp-head bnd-bf";
      head.innerHTML = `<span class="bnd-dot bnd-bf" aria-hidden="true"></span>` +
        `<span class="bp-headtxt"><span class="bp-title">Build for</span>` +
        `<span class="bp-sub">Builds compile for this GPU's arch.</span></span>`;
    }
    const hint = document.getElementById("bndPopHint");
    if (hint) { hint.hidden = true; hint.innerHTML = ""; }
    const liveEl = document.getElementById("bndPopLive");
    if (liveEl) { liveEl.hidden = true; writeLive(liveEl, ""); }
    paintSassLine();
    const set = document.getElementById("bndPopSettings");
    if (set && !set.onclick)
      set.onclick = () => { if (POP) POP.close(true); if (window.KSettingsDialog) KSettingsDialog.open("server"); };
  }

  function rested(t) {
    const was = LIVE_RESTING;
    LIVE_RESTING = !!(t && t.json && t.json.resting);
    if (LIVE_RESTING) { LIVE_Q = null; LIVE_W = null; paintLive(); }
    else if (was) LIVE_W_AT = 0;
    return LIVE_RESTING;
  }

  async function liveTick(poll) {
    if (B.CPU || Q_OUT) return;
    const open = LIVE.now();
    Q_OUT = true;
    let t;
    try {
      if (B.OWN) {
        const g = await KboxLink.gpuQueue();
        if (!open.live() || !B.OWN) return;
        OWN_Q_FRESH = true;
        if (g && g.queue) settleQueueMarks({ entries: g.queue });
        paintLive();
        return;
      }
      t = await Panes.httpJson(Q_READ, pollOpts(poll, 15000));
      if (t.status === 404 && Q_READ === "api/gpu_queue") {
        Q_READ = "api/status";
        t = await Panes.httpJson(Q_READ, pollOpts(poll, 15000));
      }
    } finally { Q_OUT = false; }
    if (!open.live() || rested(t)) return;
    if (t.parsed && t.json) {
      const b = Q_READ === "api/status" ? (t.json.execution || {}).default_boundary : t.json.default_boundary;
      if (!B.WHERE_SAVING && b !== undefined && (b || null) !== (B.DEFAULT_B || null)) {
        B.DEFAULT_B = b || null;
        B.forgetBoundary();
        B.renderCtl();
        B.notifyCatalog();
        B.refresh(true);
        return;
      }
      const q = t.json.gpu_queue || { shown: false };
      LIVE_Q = aboutOther(q) ? null : q;
      if (LIVE_Q && Array.isArray(LIVE_Q.entries)) settleQueueMarks(LIVE_Q);
    }
    paintLive();
  }

  async function warmTick(poll) {
    if (B.CPU || W_OUT || Date.now() - LIVE_W_AT < (stopFollowing() ? STOP_POLL_MS - 500 : 20000)) return;
    LIVE_W_AT = Date.now();
    const open = LIVE.now();
    W_OUT = true;
    let t;
    try {
      if (B.OWN) {
        const before = B.ownKwSig();
        const g = await KboxLink.gpuStatus();
        if (!open.live() || !B.OWN) return;
        if (g && g.queue) { OWN_Q_FRESH = true; settleQueueMarks({ entries: g.queue }); }
        if (B.ownKwSig() !== before) B.renderCtl(); else paintLive();
        return;
      }
      t = await Panes.httpJson("api/gpu_warm", pollOpts(poll, 30000));
    } finally { W_OUT = false; }
    if (!open.live() || rested(t)) return;
    const w = t.parsed ? t.json : { ok: false, error: t.err || "unreachable" };
    const blocked = kwBlocked();
    LIVE_W = aboutOther(w) ? null : w;
    if (kwBlocked() !== blocked) B.renderCtl();
    B.noteWarmDefault(LIVE_W);
    paintLive();
  }

  function kwBlocked() {
    const SINGLE_USE = "Single-use: every run of this lane (the untrusted posture) gets a fresh container, so " +
      "no window keeps one up.";
    if (!(LIVE_W && LIVE_W.supported === false)) return "";
    return LIVE_W.pool ? SINGLE_USE : (LIVE_W.why || "This boundary keeps no window.");
  }

  function liveOpen() {
    if (B.CPU || Panes.preview()) return;
    LIVE.cancel();
    liveTick(); warmTick();
    clearInterval(liveTimer);
    liveTimer = setInterval(() => {
      if (Panes.preview()) { clearInterval(liveTimer); liveTimer = null; return; }
      if (document.hidden) return;
      liveTick(true); warmTick(true);
    }, 3000);
  }

  function liveClose() {
    LIVE.cancel();
    LIVE_RESTING = false;
    Q_OFFERED = false;
    Q_KEPT = false;
    Q_ALL = false;
    if (B.OWN_KW_ERR) {
      B.OWN_KW_ERR = null;
      if (B.OWN) B.renderCtl();
    }
    if (B.SAVE_ERR) { B.SAVE_ERR = null; B.renderCtl(); }
    STOP = null;
    OWN_Q_FRESH = false; OWN_Q_SINCE = 0;
    const el = document.getElementById("bndPopLive");
    if (el) { el.style.minHeight = ""; LIVE_HTML.delete(el); }
    clearInterval(liveTimer); liveTimer = null;
    if (chipBtn) chipBtn.classList.remove("ks-open");
  }

  // a first status read that failed (boundary.js: dormant) empties the chip host, so an open popover closes with
  // it (its onClose, liveClose, ends the live polls)
  function closePop() { if (POP) POP.close(); }

  function queueRowHtml(e, own) {
    const stopping = e.state === "stopping";
    const st = e.state === "running" ? "bp-run" : stopping ? "bp-stopping" : "bp-wait";
    const who = own ? "" : e.mine ? ' <span class="bp-mine">yours</span>'
      : " " + (e.actor === "human" ? "a person" : "agent");
    const ms = e.state === "running" ? e.running_ms : e.waiting_ms;
    const word = e.state === "running" ? "running " : stopping ? "stopping" : "waiting ";
    const state = stopping ? "stopping" + (e.ended_why ? ": " + e.ended_why : "") : word + secs(ms);
    const id = String(e.id);
    const act = stopping ? ""
      : (e.cancelling || Q_STOPPING.has(id)) ? '<span class="bp-qstop">stopping</span>'
      : e.cancellable ? `<button type="button" class="bp-qcancel" data-ks-act="q-cancel" data-qid="${esc(id)}"` +
        (Q_BUSY.has(id) ? ' disabled aria-busy="true"' : "") + `>Cancel</button>` : "";
    const err = Q_ERR.has(id) ? `<div class="bp-qerr" data-ks-key="qerr-${esc(id)}" role="status">${esc(Q_ERR.get(id))}</div>` : "";
    const when = stopping ? '<span class="bp-qstop">stopping</span>'
      : `<span class="bp-sr">${esc(word)}</span>${secs(ms)}`;
    return `<div class="bp-qrow" data-ks-key="qrow-${esc(id)}" title="${esc(state)}"><span class="bp-state ${st}" aria-hidden="true"></span>` +
      `<span class="bp-qtool">${esc(own ? OWN_TOOL[e.tool] || "run" : e.tool || "run")}` +
      `${e.items ? " ×" + esc(e.items) : ""}</span>${who}<span class="bp-qt">${when}</span>` +
      act + `</div>` + err;
  }

  function lineRowHtml(w) {
    const cid = typeof w.cancel_id === "string" ? w.cancel_id : "";
    const runs = `${Number(w.runs) || 0} ${Number(w.runs) === 1 ? "run" : "runs"}`;
    const state = `waiting for a place: the GPU line for all people is full (${runs})`;
    return `<div class="bp-qrow" data-ks-key="lrow-${esc(cid || runs)}" title="${esc(state)}"><span class="bp-state bp-wait" aria-hidden="true"></span>` +
      `<span class="bp-qtool">${esc(w.op === "sassrun" ? "run" : w.op || "run")}</span>` +
      `<span class="bp-qt"><span class="bp-sr">waiting for a place: </span>` +
      `line full · ${runs} · ${secs((Number(w.waited_s) || 0) * 1000)}</span>` +
      (cid ? `<button type="button" class="bp-qcancel" data-ks-act="q-cancel" data-cid="${esc(cid)}"` +
        (L_BUSY.has(cid) ? ' disabled aria-busy="true"' : "") + `>Cancel</button>` : "") + `</div>`;
  }

  function queueHtml(q, own) {
    if (!q) return /* not a wait: a tooltip, native option or abbreviated value. */ '<span class="bp-v bp-dim">…</span>';
    const line = own ? [] : linesOf(q);
    const lineList = line.map(lineRowHtml).join("");
    const placeWords = line.length ? `<b>${line.length}</b> of yours waiting for a place` : "";
    if (q.shown === false) {
      return '<span class="bp-v">' + ["not shown on this serve", placeWords].filter(Boolean).join(" · ") + '</span>' +
        (lineList ? `<div class="bp-q bp-v" style="grid-column:2">${lineList}</div>` : "");
    }
    if (q.pending) return '<span class="bp-v">' + KElapsed.wait("asking…", q.startedAt) + '</span>';
    if (q.error) return `<span class="bp-v" title="${esc(q.error)}">not available</span>`;
    const t = q.totals || {};
    const all = Array.isArray(q.entries) ? q.entries.filter(Boolean) : [];
    const rows = all.filter((e) => !Q_GONE.has(String(e.id)));
    const gone = all.length - rows.length;
    const goneIn = (state) => all.filter((e) => Q_GONE.has(String(e.id)) && e.state === state).length;
    const goneRun = goneIn("running"), goneStop = goneIn("stopping");
    const run = Math.max(0, (Number(t.running) || all.filter((e) => e.state === "running").length) - goneRun);
    const wait = Math.max(0, (Number(t.waiting) || all.filter((e) => e.state === "waiting").length) -
      (gone - goneRun - goneStop));
    const stop = Math.max(0, (Number(t.stopping) || all.filter((e) => e.state === "stopping").length) - goneStop);
    const counts = run || wait || stop
      ? `<b>${run}</b> running · <b>${wait}</b> waiting` + (stop ? ` · <b>${stop}</b> stopping` : "") : "";
    const head = [counts, placeWords].filter(Boolean).join(" · ") || '<span class="ok">idle</span>';
    const shown = Q_ALL ? rows : rows.slice(0, 4);
    const hidden = rows.slice(shown.length);
    const hiddenMine = own ? 0 : hidden.filter((e) => e.mine).length;
    const more = hidden.length ? `<button type="button" class="bp-qmore" data-ks-act="q-more">+${hidden.length} more` +
      (hiddenMine ? `, ${hiddenMine} of them yours` : "") + `</button>` : "";
    const list = lineList + shown.map((e) => queueRowHtml(e, own)).join("");
    return `<span class="bp-v">${head}</span>` +
      (list ? `<div class="bp-q bp-v" style="grid-column:2">${list}${more}</div>` : "");
  }

  async function cancelQueueRow(id) {
    if (Q_BUSY.has(id)) return;
    Q_BUSY.add(id);
    Q_ERR.delete(id);
    paintLive();
    const body = { id: Number(id) };
    if (LIVE_Q && LIVE_Q.boundary) body.boundary = LIVE_Q.boundary;
    const r = B.OWN ? await KboxLink.gpuCancel(Number(id)) : await Panes.op("gpu_queue_cancel", body);
    Q_BUSY.delete(id);
    if (r && r.ok === true) (r.freed === false ? Q_STOPPING : Q_GONE).add(id);
    else Q_ERR.set(id, (r && r.error) || "The run was not cancelled.");
    paintLive();
    if (POP && POP.isOpen()) liveTick();
  }

  async function cancelLineRow(cid) {
    if (L_BUSY.has(cid)) return;
    L_BUSY.add(cid);
    paintLive();
    try { await Panes.httpPost("api/cancel", { cancel_id: cid }); } catch (e) { L_BUSY.delete(cid); }
    paintLive();
    if (POP && POP.isOpen()) liveTick();
  }

  function settleQueueMarks(q) {
    const ids = new Set((q && Array.isArray(q.entries) ? q.entries : []).filter(Boolean).map((e) => String(e.id)));
    for (const set of [Q_GONE, Q_STOPPING]) for (const id of [...set]) if (!ids.has(id)) set.delete(id);
    for (const id of [...Q_ERR.keys()]) if (!ids.has(id)) Q_ERR.delete(id);
    const cids = new Set(linesOf(q).map((w) => w.cancel_id));
    for (const cid of [...L_BUSY]) if (!cids.has(cid)) L_BUSY.delete(cid);
  }

  function warmRoom(cls, tip, face, gt, alsoRoom, own) {
    if (!gt) return `<span class="${cls}" title="${esc(tip)}">${face}</span>`;
    return `<span class="${cls} bp-warm-room${own ? " bp-warm-own" : ""}" title="${esc(tip)}">` +
      `<span class="bp-warm-face">${face}</span>` +
      `<span class="bp-warm-ghost" aria-hidden="true"><span class="bp-state"></span>${waitingHtml(gt)}` +
      `${alsoRoom || ""}</span></span>`;
  }

  function warmHtml(w, kw, st) {
    const SINGLE_USE = "Single-use: every run of this lane (the untrusted posture) gets a fresh container, so " +
      "no window keeps one up.";
    const k = kw || { la: w && w.last_apply, want: w && w.setting_keep_warm_s, ready: B.KW_READY && !B.kwReadOnly(),
                      at: B.probeStartedAt };
    if (!w) return '<span class="bp-v bp-dim">' + KElapsed.wait("checking…", k.at) + '</span>';
    if (w.ok === false)
      return warmRoom("bp-v", w.error || "", esc(k.notKnown || "not known") + (k.also || ""), k.gt, k.alsoRoom, true);
    if (w.supported === false)
      return w.pool ? `<span class="bp-v bp-warm" title="${esc(SINGLE_USE)}">single-use</span>`
        : `<span class="bp-v" title="${esc(w.why || "")}"><span class="ok">always warm</span> · ` +
          `${B.sharedGpu() ? "shared GPU" : "dedicated GPU"}</span>`;
    const fmt = (v) => KSettings.spec("server.keepWarm").fmt(v);
    const n = Number(w.runners) || 0, busy = Number(w.running_inputs) > 0, b = Number(w.backlog) || 0, waits = b > 0;
    const noGpu = waits && !w.warm && !n;
    const state = w.warm ? "warm" : noGpu ? waitingHtml(w.gpu_type) : waits ? "warming" : "cold";
    const win = w.window_s != null ? fmt(w.window_s) : null;
    const tip = (w.warm ? `${n} container${n === 1 ? "" : "s"} up, ${busy ? "running" : "idle"}`
      : noGpu ? `${b} run${b === 1 ? "" : "s"} waiting while Modal looks for a free GPU`
      : waits ? "A run waits while Modal starts a container" : "No container up: the next run starts one") +
      (win ? ` · ${win} idle window` + (w.window_source ? ` (${w.window_source})` : "") : "") +
      (w.gpu_type && !noGpu ? " · " + w.gpu_type : "");
    const la = k.la, want = k.want;
    const mark = (face, tipTxt) => k.ready
      ? `<button type="button" class="bp-repush warn" data-ks-act="repush" title="${esc(tipTxt + " Press to push it again.")}">${esc(face)}</button>`
      : `<span class="warn" title="${esc(tipTxt)}">${esc(face)}</span>`;
    let off = "";
    if (la && la.ok === false && (la.keep_warm_s == null) === (want == null) &&
        (want == null || Number(la.keep_warm_s) === Number(want)))
      off = mark("not applied", "The last push of this choice failed: " + (la.error || "?") + ".");
    else if (want !== undefined && win && (want == null
        ? (w.window_source || "deploy default") !== "deploy default"
        : Number(w.window_s) !== Math.max(2, Number(want) || 0)))
      off = mark("pool " + win, "The pool runs a " + win + " window, not the one chosen here (another " +
        "client's, a deploy's, or a push that failed).");
    const stopping = !!st && st.since != null;
    const face = stopping
      ? `<span class="bp-state bp-wait" aria-hidden="true"></span><span class="warn">` +
        `${KElapsed.wait("stopping…", st.since)}</span>` + (k.also || "")
      : `<span class="bp-state ${w.warm ? "bp-run" : waits ? "bp-wait" : ""}" aria-hidden="true"></span>` +
        `<span class="${w.warm ? "ok" : waits ? "warn" : "bp-dim"}">${state}</span>` +
        (busy ? " · busy" : "") + (off ? " · " + off : "") + (k.also || "");
    return warmRoom((st ? "" : "bp-v ") + "bp-warm", stopping ? st.tip : tip, face, w.gpu_type,
      k.alsoRoom === undefined ? k.also : k.alsoRoom, !!k.gt);
  }

  const stopAtOf = (w) => (typeof w.stop_at === "number" && Number.isFinite(w.stop_at) ? w.stop_at : null);
  const stopKey = () => (B.OWN ? "own " + ((B.ownState() || {}).link || "") : "server " + (B.DEFAULT_B || "")) + " " +
    (B.effectiveDefault() || "");
  const stopMine = () => (STOP && STOP.key === stopKey() ? STOP : null);
  const poolUp = (w) => !!w.warm || Number(w.runners) > 0 || Number(w.backlog) > 0;
  const noContainer = (w) => !w.warm && !(Number(w.runners) > 0);
  const stopFollowing = () => { const m = stopMine(); return !!m && m.phase === "stopping"; };

  function stopView(w) {
    if (!w || w.ok === false || w.supported === false) return null;
    if (B.OWN) {
      const g = B.ownState();
      if (!g || !g.api) return null;
      return g.stopWarm ? { offered: true, why: "", force: true }
        : { offered: false, why: KboxLink.STOP_UPDATE_TEXT, force: false };
    }
    const s = LIVE_W && LIVE_W.stop;
    if (!s || typeof s !== "object") return null;
    return { offered: s.offered === true, why: s.offered === true ? "" : plainWords(s.why), force: s.force === true };
  }

  function stoppingSince(w) {
    if (!poolUp(w)) return null;
    const mine = stopMine();
    if (mine && (mine.phase === "sending" || mine.phase === "stopping")) return mine.startedAt;
    const at = stopAtOf(w);
    if (at === null) return null;
    if (STOP_AT.at !== at) STOP_AT = { at, start: performance.now(), settled: false };
    if (STOP_AT.settled || performance.now() - STOP_AT.start >= STOP_SHOW_S * 1000) return null;
    return STOP_AT.start;
  }

  function settleStop(w) {
    const at = stopAtOf(w);
    if (at !== null && noContainer(w) && !(STOP_AT.at === at && STOP_AT.settled))
      STOP_AT = { at, start: 0, settled: true };
    const mine = stopMine();
    if (mine && mine.phase === "stopping" && (noContainer(w) || performance.now() >= mine.until)) mine.phase = "said";
  }

  function stopAsk(n) {
    return CAT.stopAskText(n, B.OWN);
  }

  function stopRefusal(r) {
    if (B.OWN) return (r && r.error) || "The GPU was not stopped.";
    if (!r || r.stage === "unreachable" || r.stage === "malformed")
      return "The server didn't answer, so the GPU was not stopped.";
    const gpu = "the " + B.includedGpu();
    switch (r.code) {
      case "pool_busy": return "You can stop " + gpu + " only while nothing runs or waits on it.";
      case "owner_only": return "Only the owner can stop " + gpu + ".";
      case "force_not_allowed": return "Only the owner can stop " + gpu + " while runs are on it.";
      case "stop_rate_limited":
        return KboxLink.gpuRefusal("stop_warm", "stop_rate_limited", { seconds: r.retry_after_s });
      default: return plainWords(r.error) || "The GPU was not stopped.";
    }
  }

  function warmRowHtml(w, kw) {
    const sv = stopView(w);
    if (!sv) return warmHtml(w, kw);
    settleStop(w);
    const mine = stopMine(), since = stoppingSince(w), up = poolUp(w);
    const held = since != null || (!!mine && mine.phase === "confirm");
    const face = warmHtml(w, kw, { since, tip: (mine && mine.text) || STOP_ASKED });
    const btn = up
      ? `<span class="bp-wstop-act" title="${esc(sv.why || (held ? "" : STOP_TIP))}">` +
        `<button type="button" id="bndWarmStop" class="bp-wstop-btn" data-ks-act="warm-stop"${sv.offered ? "" : " disabled"}` +
        `${held ? ' aria-disabled="true"' : ""}>Stop</button></span>`
      : `<span class="bp-wstop-act bp-wstop-ghost" aria-hidden="true">` +
        `<button type="button" class="bp-wstop-btn" tabindex="-1">Stop</button></span>`;
    let said = "", bad = false;
    if (mine && mine.phase === "confirm")
      said = `${esc(stopAsk(mine.n))} <span class="bp-wstop-ask">` +
        `<button type="button" id="bndWarmStopYes" class="bp-wstop-btn bp-wstop-yes" data-ks-act="warm-stop-yes">Stop</button> ` +
        `<button type="button" id="bndWarmStopNo" class="bp-wstop-btn" data-ks-act="warm-stop-no">Cancel</button></span>`;
    else if (mine && mine.text) { said = esc(mine.text); bad = !!mine.bad; }
    else if (up && sv.why) said = esc(sv.why);
    return `<span class="bp-v bp-wstop">${face}${btn}<span class="bp-wstop-said${bad ? " bp-wstop-bad" : ""}" ` +
      `role="status">${said}</span></span>`;
  }

  function pressStop(b) {
    const m = stopMine();
    if (b.disabled || b.getAttribute("aria-disabled") === "true" || (m && m.phase !== "said")) return;
    sendStop(false);
  }

  async function sendStop(force) {
    const sv = stopView(B.OWN ? B.ownWarmRow(B.ownState()) : LIVE_W);
    const mine = STOP = { key: stopKey(), phase: "sending", startedAt: performance.now() };
    paintLive();
    let r = null;
    try {
      r = B.OWN ? await KboxLink.gpuStopWarm(B.effectiveDefault(), force)
        : await Panes.op("gpu_warm_stop", { force: !!force });
    } catch (e) { r = null; }
    if (STOP !== mine) return;
    if (r && r.stale) STOP = null;
    else if (r && r.ok === true) {
      const left = Array.isArray(r.not_stopped) ? r.not_stopped.length : 0;
      const note = plainWords(r.note) || (left ? left + (left === 1 ? " run was" : " runs were") +
        " not stopped, so the GPU stays up until they end." : "The stop was sent.");
      const at = stopAtOf(r);
      if (at !== null) STOP_AT = { at, start: mine.startedAt, settled: left > 0 };
      if (left) Object.assign(mine, { phase: "said", text: note, bad: true });
      else Object.assign(mine, { phase: "stopping", until: performance.now() + STOP_SHOW_S * 1000, bad: false, text: note });
      LIVE_W_AT = 0;
      warmTick();
    } else if (r && r.code === "pool_busy" && !force && sv && sv.force) {
      Object.assign(mine, { phase: "confirm", n: (Number(r.running) || 0) + (Number(r.waiting) || 0),
                            armedAt: performance.now() + STOP_ARM_MS });
    } else Object.assign(mine, { phase: "said", text: stopRefusal(r), bad: true });
    paintLive();
    if (mine.phase === "confirm") focusLive("bndWarmStopNo");
  }

  function answerStop(yes) {
    const mine = stopMine();
    if (!mine || mine.phase !== "confirm" || performance.now() < mine.armedAt) return;
    if (yes) sendStop(true);
    else { STOP = null; paintLive(); }
    focusLive("bndWarmStop");
  }

  function focusLive(id) {
    const b = document.getElementById(id);
    if (b && !b.disabled) b.focus({ preventScroll: true });
  }

  const liveSig = (html) => html.replace(/<span class="ks-elapsed[^>]*>[^<]*<\/span>/g, "");

  function writeLive(el, html) {
    const sig = liveSig(html);
    if (LIVE_HTML.get(el) === sig) return;
    const a = el.contains(document.activeElement) ? document.activeElement : null;
    const key = a && (a.id ? "#" + a.id : a.dataset.qid ? `[data-qid="${a.dataset.qid}"]`
      : a.dataset.cid ? `[data-cid="${CSS.escape(a.dataset.cid)}"]`
      : a.classList.contains("bp-qmore") ? ".bp-qmore" : null);
    if (window.KState && KState.patchHtml) {
      KState.patchHtml(el, html, { holdRoot: el, holdKey: "bndPopLive" });
    } else {
      el.innerHTML = html;
    }
    LIVE_HTML.set(el, sig);
    const back = key && el.querySelector(key);
    if (back && !back.disabled) back.focus({ preventScroll: true });
  }

  function paintLive() {
    const el = document.getElementById("bndPopLive");
    if (!el) return;
    if (B.OWN) {
      const kv = B.ownView(), g = B.ownState();
      el.hidden = false;
      if (!OWN_Q_FRESH && !OWN_Q_SINCE) OWN_Q_SINCE = performance.now();
      const q = !OWN_Q_FRESH || !g ? null : g.qErr ? { error: g.qErr } : g.queue ? { entries: g.queue } : null;
      const qv = q ? queueHtml(q, true)
        : '<span class="bp-v bp-dim">' + KElapsed.wait("checking…", OWN_Q_SINCE) + '</span>';
      writeLive(el, `<div class="bp-row" data-ks-key="warm-row"><span class="bp-k">warm</span>${warmRowHtml(B.ownWarmRow(g), B.ownWarmKw(g))}</div>` +
        `<div class="bp-row" data-ks-key="spend-row"><span class="bp-k">spend</span><span class="bp-v">` +
        `<span id="kbxSpend">${esc((kv && kv.spend) || "")}</span><span class="bp-spendact">` +
        `<button type="button" class="bp-link" id="kbxManage" data-ks-act="kbx-manage">${/* not a wait: an action label */ "Limit and disconnect…"}` +
        `</button></span></span></div>` +
        `<div class="bp-row" data-ks-key="queue-row"><span class="bp-k">queue</span>${qv}</div>`);
      if (POP && POP.isOpen()) el.style.minHeight = Math.max(el.offsetHeight, parseFloat(el.style.minHeight) || 0) + "px";
      return;
    }
    const up = B.PROBE && B.PROBE.ok;
    el.hidden = !up;
    if (!up) { writeLive(el, ""); return; }
    const rows = LIVE_Q && Array.isArray(LIVE_Q.entries) ? LIVE_Q.entries : [];
    const mine = LIVE_Q && (linesOf(LIVE_Q).length > 0 || LIVE_Q.shown !== false &&
      (Q_OFFERED || Q_KEPT || rows.some((e) => e && e.mine && !Q_GONE.has(String(e.id)))));
    Q_KEPT = !!mine;
    writeLive(el,
      (mine ? `<div class="bp-row" data-ks-key="queue-row"><span class="bp-k">queue</span>${queueHtml(LIVE_Q)}</div>` : "") +
      `<div class="bp-row" data-ks-key="warm-row"><span class="bp-k">warm</span>${LIVE_RESTING ? RESTING_HTML : warmRowHtml(LIVE_W)}</div>`);
    if (POP && POP.isOpen()) el.style.minHeight = Math.max(el.offsetHeight, parseFloat(el.style.minHeight) || 0) + "px";
  }

  function wireEvents() {
    const LIVE_EL = typeof document === "object" ? document.getElementById("bndPopLive") : null;
    if (LIVE_EL && !LIVE_EL.__ksLiveWired) {
      LIVE_EL.__ksLiveWired = true;
      const handlers = {
        "repush": () => { if (B.KW_READY && !B.KW_SAVING) B.setKeepWarm(KSettings.get("server.keepWarm"), null); },
        "q-cancel": (c) => { if (!c.disabled) c.dataset.cid ? cancelLineRow(c.dataset.cid) : cancelQueueRow(c.dataset.qid); },
        "q-more": () => { Q_ALL = true; paintLive(); },
        "warm-stop": (s) => pressStop(s),
        "warm-stop-yes": () => answerStop(true),
        "warm-stop-no": () => answerStop(false),
        "kbx-manage": () => { if (window.KboxLink) KboxLink.openDialog("manage"); },
      };
      if (window.KState && KState.delegate) {
        KState.delegate(LIVE_EL, handlers);
      } else {
        LIVE_EL.addEventListener("click", (e) => {
          const at = (sel) => (e.target && e.target.closest ? e.target.closest(sel) : null);
          if (at(".bp-repush")) handlers.repush();
          const c = at(".bp-qcancel"); if (c) handlers["q-cancel"](c);
          if (at(".bp-qmore")) handlers["q-more"]();
          const s = at("#bndWarmStop"); if (s) handlers["warm-stop"](s);
          if (at("#bndWarmStopYes")) handlers["warm-stop-yes"]();
          if (at("#bndWarmStopNo")) handlers["warm-stop-no"]();
          if (at("#kbxManage")) handlers["kbx-manage"]();
        });
      }
    }
    if (typeof document === "object") {
      document.addEventListener("click", (e) => {
        const b = e.target && e.target.closest ? e.target.closest(".bnd-openq") : null;
        if (!b || !POP) return;
        Q_OFFERED = true;
        POP.open();
      });
    }
  }

  window.KBoundaryPop = {
    bind, ensureChip, chipFaceHtml, keepFocus, holdFocus, paintSassLine,
    paintRunsOn, paintOwnHead, paintPop, paintCpuPop, rested, liveOpen, liveClose, closePop,
    liveTick, warmTick, kwBlocked, namesWhole, gpuSpan, warmHtml, warmRowHtml,
    queueHtml, paintLive, writeLive, wireEvents,
    hasPop: () => !!POP,
    isPopOpen: () => !!(POP && POP.isOpen()),
    popEl: () => POP_EL,
    liveW: () => LIVE_W,
    resetWarmAt: () => { LIVE_W_AT = 0; },
    dropLiveState: () => { LIVE_RESTING = false; LIVE_Q = null; LIVE_W = null; LIVE_W_AT = 0; LIVE.cancel(); if (POP && POP.isOpen()) { liveTick(); warmTick(); } },
  };
})();
