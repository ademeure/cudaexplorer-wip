"use strict";
// busy.js — window.KBusy: the one place that says what is running (docs/WEBUI_MAP.md "The busy
// indicator"). Every op the page sends and waits on registers here while it is out: the Execution
// pane's busy line (outputpane.js showBusy: run, time, CUDA trace, SASS trace, NCU profile, Warp
// Timeline, a compare, a measure), the source build tick (livestatus.js startTick: a build, its
// phase B, an inline-SASS patch, an armed trace) and the SASS editor's apply and check. It paints
// two things that take no layout space from anything else:
//   * #ksBusyBar, a thin bar along the window's top edge in --busy, sweeping while anything runs
//     (a still bar under prefers-reduced-motion): the cue seen from anywhere on the page;
//   * #ksBusy, one chip in the pane bar right after its controls (basis 0: it never wraps the bar
//     or moves a control): the stop ring (a press cancels, through the owner's own [cancel]), the
//     op's name and its seconds; the owner's own words ride the hover, a click on the name shows
//     the pane that has them. An owner's tail (the GPU-wait chip, outputpane.js) comes last, so
//     nothing before it moves.
// The pane lines stay where they are (their words, stage and verdict); this is the summary of all
// of them. The newest op leads (one press is one op, view() below); "+N" counts the others, after
// the tail. The tab's title starts with "● <op>".
(function () {
  const ENTRIES = new Map();   // key -> {op, t0, seq, title, host, pane, extra}
  let SEQ = 0, TICK = null, PAINT = null, QUEUE = null, SHOWN = null;
  const BASE_TITLE = (typeof document !== "undefined" && document.title) || "CUDA Explorer";
  // An end and the next begin within this window are one op to the eye (a build hands its tick to
  // phase B, a build-first press hands its line to the run): no flicker between them.
  const LINGER_MS = 160;

  const clock = ms => window.KElapsed?.format(ms) || "";
  const words = (v) => String(typeof v === "function" ? (v() || "") : (v || "")).replace(/\s+/g, " ").trim();
  const hostOf = (e) => (typeof e.host === "string" ? document.querySelector(e.host) : e.host) || null;
  // The owner's cancel, as a person presses it: its line's FIRST [cancel], which is always the op's own (a queued
  // build's line adds "cancel the <op> ahead" after it: never that one). Sent already, or none: no stop.
  const firstCancel = (e) => { const h = hostOf(e); return h ? h.querySelector(".ed-cancel") : null; };
  // What the ring presses: the owner's own cancel when it has no line of its own (a rebuild, staleness.js), else its
  // line's [cancel], else the [cancel] its owner keeps while another view took its line (`away`: an element off the
  // page, pressed by its page action, outputpane.js awayCancel). {press, tip}, or null once it was sent or there is none.
  const sent = (c) => c.classList.contains("ed-cancelling") || !!c.dataset?.sent || /cancelling/.test(c.textContent);
  function cancelOf(e) {
    if (typeof e.cancel === "function") return e.cancelling?.() ? null : { press: e.cancel, tip: null };
    const c = firstCancel(e);
    if (c) return c.tagName === "A" && !c.classList.contains("ed-cancelling")
      ? { press: () => c.click(), tip: c.getAttribute("title") } : null;
    const a = typeof e.away === "function" ? e.away() : null;
    return a && !sent(a) && window.PageActs ? { press: () => PageActs.press(a), tip: a.getAttribute("title") } : null;
  }
  const cancelling = (e) => {
    if (typeof e.cancel === "function") return !!e.cancelling?.();
    const c = firstCancel(e), a = !c && typeof e.away === "function" ? e.away() : null;
    return c ? c.classList.contains("ed-cancelling") : !!(a && sent(a));
  };

  // key: the owner's slot ("exec", "build", "sassedit", ...); one entry per key, a new begin replaces it.
  // `chipOnly`: someone else's op (an agent's, agentactivity.js), quiet too: the chip alone shows it.
  // o: {op: "build", t0: when it started (performance.now() clock; default: the key's running clock, else now),
  //     title: words, or a function of them, for the hover; host: the owner's line (an element or a
  //     selector), whose [cancel] the ring presses; pane: the pane id that shows the detail;
  //     extra: (box) => paints the chip's tail into `box` (kept while the key leads);
  //     cancel: () => cancels the op, for an owner with no line of its own, and cancelling: () => true once sent;
  //     away: () => the op's [cancel] element while another view took its line off the page, else null;
  //     alive: () => false once the op is over, a net for an end its owner did not send (read each second)}
  function begin(key, o) {
    const prev = ENTRIES.get(key);
    const e = Object.assign({}, o || {});
    e.op = String(e.op || "running");
    e.t0 = Number.isFinite(e.t0) ? e.t0 : prev?.t0 ?? performance.now();
    e.seq = ++SEQ;
    ENTRIES.set(key, e);
    schedule(0);
    return e.seq;
  }
  // Only the begin that owns the key ends it (its token), or any begin with none.
  function end(key, token) {
    const e = ENTRIES.get(key);
    if (!e || (token != null && token !== e.seq)) return false;
    ENTRIES.delete(key);
    schedule(ENTRIES.size ? 0 : LINGER_MS);
    return true;
  }
  // The fields given replace the entry's (its clock and lead stay); false: nothing runs under `key`. An entry whose
  // owner says it is over goes now, not at the next paint: by then a newer op's hold can make its `alive` read true
  // again (the Execution line's entry outlived its time step into the CUDA trace step after it).
  function update(key, patch) {
    const e = ENTRIES.get(key);
    if (!e) return false;
    Object.keys(patch || {}).forEach((k) => { if (patch[k] !== undefined && k !== "seq") e[k] = patch[k]; });
    let gone = false;
    try { gone = typeof e.alive === "function" && !e.alive(); } catch (err) { gone = true; }
    if (gone) ENTRIES.delete(key);
    schedule(gone && !ENTRIES.size ? LINGER_MS : 0);
    return true;
  }
  // An owner with one busy flag: `o` while it runs (begun the first time, updated after), null once over.
  function sync(key, o) {
    if (!o) return end(key);
    return update(key, o) || begin(key, o);
  }
  // an entry whose owner says it is over leaves at the next paint
  function prune() {
    ENTRIES.forEach((e, k) => {
      let gone = false;
      try { gone = typeof e.alive === "function" && !e.alive(); } catch (err) { gone = true; }
      if (gone) ENTRIES.delete(k);
    });
  }
  // What the face shows. An owner's quiet entry (an armed fire between a build and its run, a queue between
  // steps) only bridges: any other op leads over it and it is never counted. Two entries naming one op (a CUDA
  // trace press: the Execution line and the source tick; a build-first chain: "build \u2192 run" and its build) are
  // one, the Execution line's leading: its clock and its [cancel] are the press's. "+N" counts the other ops.
  const sameOp = (a, b) => a === b || a.startsWith(b + " \u2192") || b.startsWith(a + " \u2192");
  function view() {
    const all = [...ENTRIES.entries()].sort((a, b) => b[1].seq - a[1].seq);
    const real = all.filter(([, e]) => !e.quiet);
    const pool = real.length ? real : all;
    if (!pool.length) return null;
    const first = pool[0][1];
    const group = pool.filter(([, e]) => e.group != null && first.group != null
      ? e.group === first.group : sameOp(e.op, first.op));
    const lead = group.find(([k]) => k === "exec") || group[0];
    return { key: lead[0], e: lead[1], others: real.filter((x) => !group.includes(x)).map(([, e]) => e) };
  }
  const lead = () => { const v = view(); return v ? [v.key, v.e] : null; };

  function schedule(ms) {
    if (PAINT != null) clearTimeout(PAINT);
    PAINT = setTimeout(() => { PAINT = null; paint(); }, ms);
  }
  // the clock's tick never cuts a linger short
  const tick = () => {
    const shown = SHOWN && ENTRIES.get(SHOWN), el = SLOT?.querySelector(".kb-clock");
    if (shown && el) KElapsed.wait("", shown.t0, {clockHost: el});
    if (PAINT == null) paint();
  };

  let BAR = null, SLOT = null;
  function bar() {
    if (BAR && BAR.isConnected) return BAR;
    BAR = document.getElementById("ksBusyBar");
    if (!BAR) {
      BAR = document.createElement("div");
      BAR.id = "ksBusyBar";
      BAR.setAttribute("aria-hidden", "true");
      document.body.appendChild(BAR);
    }
    return BAR;
  }
  // The chip's home: the pane bar, after its controls; the recordings note gives it its spot while
  // it shows (busy.css). No pane bar: the top bar alone.
  function slot() {
    const pb = document.querySelector(".pane-bar");
    if (!pb) return null;
    if (SLOT && SLOT.parentElement === pb) return SLOT;
    SLOT = document.getElementById("ksBusy") || document.createElement("div");
    SLOT.id = "ksBusy";
    // no live region: the owners' lines (#opHeadline, #edStatus) already speak; a third would repeat each op
    SLOT.setAttribute("role", "group");
    SLOT.setAttribute("aria-label", "Running");
    SLOT.hidden = true;
    SLOT.innerHTML =
      '<span class="kb-chip">' +
        '<button type="button" class="kb-ring" aria-label="Cancel" disabled><span class="kb-sq"></span></button>' +
        '<button type="button" class="kb-op"></button>' +
        '<span class="kb-clock" aria-hidden="true"></span>' +
      "</span>" +
      '<span class="kb-extra"></span>' +
      // last: its coming and going moves nothing before it, the GPU-wait pick included
      '<span class="kb-more" hidden></span>';
    SLOT.querySelector(".kb-ring").onclick = () => {
      const l = lead(), a = l && cancelOf(l[1]);
      if (a) a.press();
      schedule(0);
    };
    // the pane with the op's own words: shown, or (a maximised pane, a phone) brought to the front as its pill does
    SLOT.querySelector(".kb-op").onclick = () => {
      const l = lead(), P = window.Panes, id = l && l[1].pane;
      if (!id || !P) return;
      const f = P.layout ? P.layout().focused : null;
      if (f && f !== id && P.focusPane) P.focusPane(id);
      else if (P.setPaneVisible) P.setPaneVisible(id, true);
    };
    pb.appendChild(SLOT);
    return SLOT;
  }
  const setText = (el, t) => { if (el.textContent !== t) el.textContent = t; };
  const setAttr = (el, k, v) => { if (el.getAttribute(k) !== v) el.setAttribute(k, v); };
  // a hover tip: while the tip layer (tooltips.js) holds an open one it is parked in data-kstip, so a repaint
  // writes there, or the element would grow a second, native title under the pointer
  const setTip = (el, v) => {
    if (v == null) { el.removeAttribute("title"); el.removeAttribute("data-kstip"); return; }
    setAttr(el, el.hasAttribute("data-kstip") ? "data-kstip" : "title", v);
  };

  function paint() {
    if (typeof document === "undefined" || !document.body) return;
    // an open "run on…" list in the tail is never repainted under the reader (docs/CHROME.md "Open lists hold repaints")
    if (SLOT && window.KHold && KHold.defer(SLOT, "busy", paint)) return;
    prune();
    const v = view(), l = v && [v.key, v.e], on = !!v;
    // A build the agent's request sent (the source pane's tick, which never knows who asked) says so, as an agent's
    // run does on the Execution line (outputpane.js busyOp): on lane PAIR-EXP-the host's walk the person watched "inline
    // SASS 98 s" with nothing saying their agent had asked for it. Only while the agent's step is a build: a build the
    // person's own auto-build fires during the agent's other steps is theirs.
    const face = (e) => (v && e === v.e && v.key === "build" && !/^agent · /.test(e.op) &&
      window.PairLoop?.agentBuild?.() ? "agent · " : "") + e.op;
    // an agent's work (`chipOnly`, agentactivity.js) shows in the chip alone: the top bar and the tab title are the
    // person's own ops', so an agent working in a loop never makes the whole page look busy
    const own = [...ENTRIES.values()].filter((e) => !e.chipOnly).sort((a, b) => b.seq - a.seq)[0] || null;
    document.body.classList.toggle("ks-busy", !!own);
    bar();
    const title = own ? "● " + face(l[1].chipOnly ? own : l[1]) + " · " + BASE_TITLE : BASE_TITLE;
    if (document.title !== title) document.title = title;
    if (on && !TICK) TICK = window.KElapsed?.subscribe(tick);
    if (!on && TICK) { TICK(); TICK = null; }
    const s = slot();
    if (!s) return;
    const box = () => s.querySelector(".kb-extra");
    if (!on) {
      s.hidden = true; KElapsed.stop(s.querySelector(".kb-clock"));
      if (SHOWN != null) { SHOWN = null; box().replaceWith(Object.assign(document.createElement("span"), { className: "kb-extra" })); }
      return;
    }
    const [key, e] = l;
    // another op leads: its tail is its owner's to paint, into a fresh box
    if (SHOWN !== key) {
      SHOWN = key;
      box().replaceWith(Object.assign(document.createElement("span"), { className: "kb-extra" }));
    }
    s.hidden = false;
    // A queue's steps are launch presses (the Execution line's op) but for a CUDA trace, whose op is the source
    // pane's tick: the step's number rides the op that names the step running now.
    const qs = QUEUE && QUEUE.steps.length > 1 ? QUEUE.steps[QUEUE.at] : null;
    const V = typeof LaunchRules !== "undefined" && LaunchRules.VERBS ? LaunchRules.VERBS : {};
    // the tick's words and the verb's label differ only in case ("CUDA trace", "CUDA trace")
    const q = qs && (key === "exec" || (V[qs] && String(e.op).toLowerCase() === String(V[qs].label).toLowerCase()))
      ? " " + (QUEUE.at + 1) + "/" + QUEUE.steps.length : "";
    const op = s.querySelector(".kb-op");
    KElapsed.wait(face(e) + q, e.t0, {labelHost: op, clockHost: s.querySelector(".kb-clock")});
    const others = v.others;
    const more = s.querySelector(".kb-more");
    more.hidden = !others.length;
    setText(more, others.length ? "+" + others.length : "");
    const tip = [words(e.title) || e.op].concat(others.map(x => x.op + " · " + clock(performance.now() - x.t0)))
      .join("\n");
    setTip(op, tip);
    setTip(more, tip);
    const ring = s.querySelector(".kb-ring");
    const stop = !!cancelOf(e), going = !stop && cancelling(e);
    ring.disabled = !stop;
    ring.classList.toggle("kb-can", stop);
    ring.classList.toggle("kb-going", going);
    setAttr(ring, "aria-label", stop ? "Cancel the " + e.op : going ? "cancelling" : e.op + " running");
    // the owner's own words for what its [cancel] stops, else the op's
    setTip(ring, stop ? (cancelOf(e).tip || "Cancel the " + e.op)
      : going ? /* not a wait: a tooltip, native option or abbreviated value. */ "cancelling\u2026" : null);
    if (typeof e.extra === "function") {
      try { e.extra(box()); } catch (err) { /* the owner's tail is optional */ }
    }
  }

  // The watch loop's queue (livearmed.js `kscope:queue`): the step's number rides the op's name.
  if (typeof document !== "undefined") {
    document.addEventListener("kscope:queue", (ev) => {
      const d = ev && ev.detail;
      QUEUE = d && d.state === "running" && Array.isArray(d.steps) ? d : null;
      schedule(0);
    });
  }

  window.KBusy = {
    begin, end, update, sync, clock,
    // A dispatch's final paint ends its row, verdict and busy chip in this task.
    flush: () => { if (PAINT != null) clearTimeout(PAINT); PAINT = null; paint(); },
    // what runs, newest first ({key, op, t0})
    list: () => [...ENTRIES.entries()].sort((a, b) => b[1].seq - a[1].seq)
      .map(([key, e]) => ({ key, op: e.op, t0: e.t0 })),
    active: () => ENTRIES.size > 0,
  };
})();
