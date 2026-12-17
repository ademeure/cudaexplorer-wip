"use strict";
// The SASS pane's scoreboard focus (docs/SASS_COLUMNS.md "Scoreboard focus"). Clicking a wait digit lights the rows that
// set that scoreboard on a CFG path reaching the wait with no other wait on it between, plus the rows the wait covers
// through an unguarded setter's in-order queue (the scheduler of record's cover model, never guessed). Clicking a set
// chip lights the waits that retire it. The serve walks the graph (sbfocus.py, asked per click through sasspane.js);
// this file marks its answer. What the graph cannot say (a CALL, a row without control bits, an incomplete graph, no
// queue answer, a guarded setter) is not lit, and the legend says so. Rows re-mark on every paint (RowWin.onPaint).
(function () {
  if (typeof window === "undefined" || typeof document === "undefined") return;
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // ------------------------------------------------------------ the page
  const ROW_CLS = ["sbf-wait", "sbf-set", "sbf-ord"];
  // {flow, insns, kind, at, sbs, chip: {sb, t, pick}, tok, st: "wait" | "ok" | "err", plan, queuesAbsent, err}
  let FOCUS = null;
  let LEGEND = null;
  let TOK = 0;

  const cur = () => (window.SassFlow && SassFlow.current ? SassFlow.current() : null);
  const listing = () => document.getElementById("sass");
  const numOf = (idx) => idx + 1;          // the # column: from 1, labels not counted

  function archOf(c) {
    const r = c.insns.find((ins) => ins && ins.arch);
    /* global DATA */
    return (r && r.arch) || (typeof DATA !== "undefined" && DATA && DATA.arch) || "";
  }

  // Asks the serve for the focus FOCUS names; its answer marks the rows if FOCUS is still that click.
  function ask(c) {
    const f = FOCUS, tok = f.tok;
    SassPane.focus(c.flow, c.insns, archOf(c), { kind: f.kind, at: f.at, sbs: f.sbs }).then((a) => {
      if (!FOCUS || FOCUS.tok !== tok) return;
      const p = a && a.ok === true ? a.focus : null;
      if (p && p.kind === f.kind && p.at === f.at && Array.isArray(p.notes) &&
          (p.kind === "set" ? Array.isArray(p.waits)
            : Array.isArray(p.setters) && Array.isArray(p.inorder) && Array.isArray(p.guarded) && Array.isArray(p.noQueue))) {
        Object.assign(FOCUS, { st: "ok", plan: p, queuesAbsent: a.queues_absent || null });
      } else Object.assign(FOCUS, { st: "err", err: (a && a.error) || "the serve's answer could not be read" });
      paint();
      legend();
    });
  }

  // A windowed list holds only its band.
  function paint() {
    const L = listing();
    if (!L) return;
    L.querySelectorAll(".row.sbf-wait, .row.sbf-set, .row.sbf-ord")
      .forEach((r) => r.classList.remove(...ROW_CLS));
    L.querySelectorAll(".sbk-on, .sbk-hit").forEach((k) => k.classList.remove("sbk-on", "sbk-hit"));
    L.classList.toggle("sbf-on", !!FOCUS);
    const c = cur();
    if (!FOCUS || !c) return;
    const M = c.M;
    const rowAt = (idx) => {
      const i = M && M.arrOf ? M.arrOf[idx] : null;
      return i == null ? null : L.querySelector(`.row[data-i="${i}"]`);
    };
    const chips = (r, sel) => { if (r) r.querySelectorAll(sel).forEach((k) => k.classList.add("sbk-hit")); };
    const me = rowAt(FOCUS.at);
    if (me) {
      me.classList.add(FOCUS.kind === "wait" ? "sbf-wait" : "sbf-set");
      const on = me.querySelector(`.cg > [data-sbt="${FOCUS.chip.t}"][data-sb="${FOCUS.chip.sb}"]`);
      if (on) on.classList.add("sbk-on");
    }
    const p = FOCUS.plan;
    if (!p) return;
    if (p.kind === "wait") {
      for (const s of p.setters) {
        const r = rowAt(s.i);
        if (!r) continue;
        r.classList.add("sbf-set");
        if (/w/.test(s.how)) chips(r, `.cg > [data-sbt="wb"][data-sb="${s.k}"]`);
        if (/r/.test(s.how)) chips(r, `.cg > [data-sbt="rb"][data-sb="${s.k}"]`);
      }
      for (const o of p.inorder) { const r = rowAt(o.i); if (r) r.classList.add("sbf-ord"); }
    } else {
      for (const w of p.waits) {
        const r = rowAt(w.i);
        if (!r) continue;
        r.classList.add("sbf-wait");
        r.querySelectorAll(".cg > [data-sbt='wait']").forEach((k) => {
          if (String(k.dataset.sb).includes(String(w.k))) k.classList.add("sbk-hit");
        });
      }
    }
  }

  // ------------------------------------------------------------ the legend
  const rowsText = (list, max) => {
    const n = list.map((i) => `<button type="button" class="sbf-go" data-idx="${i}">#${numOf(i)}</button>`);
    return n.length > max ? n.slice(0, max).join(" ") + ` +${n.length - max}` : n.join(" ");
  };
  // sass_sched's mioq is the MIO queue; XU64:<root>:<widths> the XU pipe's 64-bit trip.
  const qName = (tok, q) => {
    const t = String(tok);
    return (t === "mioq" ? "MIO" : t.startsWith("XU64") ? "XU 64-bit" : t) +
      (q === "w" ? " results" : " reads");
  };
  const sbText = (sbs) => sbs.length === 6 ? "every scoreboard" : "SB" + sbs.slice().sort().join(", SB");
  function legend() {
    if (!FOCUS) { if (LEGEND) LEGEND.hidden = true; return; }
    const p = FOCUS.plan || { kind: FOCUS.kind, at: FOCUS.at, sbs: FOCUS.sbs, notes: [] };
    if (!LEGEND) {
      LEGEND = document.createElement("div");
      LEGEND.className = "sbf-legend";
      LEGEND.id = "sbfLegend";
      LEGEND.setAttribute("role", "status");
      LEGEND.addEventListener("click", (e) => {
        e.stopPropagation();
        if (e.target.closest(".sbf-x")) { clear(); return; }
        const g = e.target.closest(".sbf-go");
        if (g) go(+g.dataset.idx);
      });
      document.body.appendChild(LEGEND);
      addEventListener("resize", place);
      // the pane moves and resizes with its splitters and docking: follow it
      if (typeof ResizeObserver === "function") {
        const ro = new ResizeObserver(() => place());
        ["sassPane", "sassColHead", "sass"].forEach((id) => {
          const el = document.getElementById(id);
          if (el) ro.observe(el);
        });
      }
    }
    const X = `<button type="button" class="sbf-x" title="Clear the scoreboard focus (Esc)" ` +
      `aria-label="Clear the scoreboard focus">` + (window.KIcons ? KIcons.svg("close", { size: 11 }) : "×") + `</button>`;
    // what the walk could not follow, in words (sbfocus.py wait_focus / set_focus notes)
    const NOTE = {
      nocfg: "no control-flow graph for this listing: nothing traced",
      incomplete: "the graph misses a branch's targets (unresolved or indirect): those paths are not followed",
      call: "a CALL on the way: its body is not followed, the path stops there",
      noctrl: "a row without control bits stops the path",
    };
    const notes = (p.notes || []).map((n) => NOTE[n]).filter(Boolean);
    const CF = `<span class="sbf-why" title="Every path of the flow's control-flow graph, loops ` +
      `included">along the CFG</span>`;
    let h;
    if (FOCUS.st !== "ok") {
      // the serve's walk is out, or did not come
      h = `<span class="sbf-sw sbf-sw-${p.kind}"></span>${p.kind} <b>${esc(sbText(p.sbs))}</b> #${numOf(p.at)} · ` +
        `<span class="sbf-why">${FOCUS.st === "wait"
          ? KElapsed.wait("asking the serve…", KElapsed.start(FOCUS))
          : `the serve could not walk it: ${esc(FOCUS.err)}`}</span>`;
    } else if (p.kind === "set") {
      h = `<span class="sbf-sw sbf-sw-set"></span>set <b>${esc(sbText(p.sbs))}</b> #${numOf(p.at)} · ` +
        (p.waits.length ? `<span class="sbf-sw sbf-sw-wait"></span>waited ${rowsText(p.waits.map((w) => w.i), 8)}`
          : "no wait on it on any path");
    } else {
      const setI = [...new Set(p.setters.map((s) => s.i))];
      h = `<span class="sbf-sw sbf-sw-wait"></span>wait <b>${esc(sbText(p.sbs))}</b> #${numOf(p.at)} · ` +
        (setI.length ? `<span class="sbf-sw sbf-sw-set"></span>set ${rowsText(setI, 8)}`
          : "no row sets it on a path to here");
      if (p.inorder.length) {
        // one group per queue: "LDS results the reported case, MIO operand reads the reported case"
        const groups = new Map();
        p.inorder.forEach((o) => {
          const k = qName(o.token, o.q);
          if (!groups.has(k)) groups.set(k, []);
          groups.get(k).push(o.i);
        });
        h += ` · <span class="sbf-sw sbf-sw-ord"></span><span title="Earlier rows of the setter's in-order ` +
          `queue: when this wait passes, their results are written (a write queue) ` +
          `or their operands read (a read queue)">in order</span>: ` +
          [...groups].map(([k, is]) => `${esc(k)} ${rowsText(is, 6)}`).join(", ");
      }
      const why = [];
      if (FOCUS.queuesAbsent) why.push(`no in-order queue data (${esc(FOCUS.queuesAbsent)}): the setters only`);
      else {
        if (p.noQueue.length) why.push(`${p.noQueue.map((i) => "#" + numOf(i)).join(" ")}: no in-order queue`);
        if (p.guarded.length) why.push(`${p.guarded.map((i) => "#" + numOf(i)).join(" ")}: guarded, covers no earlier row`);
      }
      if (why.length) h += ` <span class="sbf-why">· ${why.join(" · ")}</span>`;
    }
    if (notes.length) h += ` <span class="sbf-why sbf-note">· ${esc(notes.join(" · "))}</span>`;
    LEGEND.innerHTML = h + ` · ${CF}${X}`;
    LEGEND.hidden = false;
    place();
  }
  // An overlay under the column header: no row moves.
  function place() {
    const pane = document.getElementById("sassPane");
    if (!LEGEND || LEGEND.hidden || !pane) return;
    const r = pane.getBoundingClientRect();
    // a pane that is not on screen (closed, another pane maximized): no legend
    const off = pane.offsetParent === null || r.width < 40 || r.height < 40;
    LEGEND.style.visibility = off ? "hidden" : "";
    if (off) return;
    const head = document.getElementById("sassColHead");
    const hr = head && head.offsetParent ? head.getBoundingClientRect() : null;
    const top = hr && hr.bottom > r.top ? hr.bottom : r.top + 40;
    // Never left of where the code starts: the gutter stays in view.
    const L = listing(), code = L && L.querySelector(".row[data-i] > .code");
    const cx = code ? code.getBoundingClientRect().left : r.left;
    const lo = Math.min(Math.max(r.left + 10, cx + 8), r.right - 170);
    LEGEND.style.maxWidth = Math.round(Math.max(160, r.right - 10 - lo)) + "px";
    LEGEND.style.left = "0px";
    const w = LEGEND.offsetWidth;
    LEGEND.style.left = Math.round(Math.max(lo, r.right - 10 - w)) + "px";
    LEGEND.style.top = Math.round(Math.max(0, top + 4)) + "px";
  }
  function go(idx) {
    const c = cur(), L = listing();
    if (!c || !L || !c.M) return;
    const i = c.M.arrOf[idx];
    let r = L.querySelector(`.row[data-i="${i}"]`);
    const W = window.RowWin && RowWin.of ? RowWin.of(L) : null;
    if (!r && W && W.reveal) { W.reveal(i); r = L.querySelector(`.row[data-i="${i}"]`); }
    if (r) r.scrollIntoView({ block: "center" });
  }

  // ------------------------------------------------------------ the clicks
  function set(f) {
    FOCUS = f;
    paint();
    legend();
  }
  function clear() { if (FOCUS) set(null); }
  /** The character of `cell`'s text under the pointer's x, or "". */
  function charAt(cell, x) {
    const t = cell.firstChild;
    if (!t || t.nodeType !== 3) return "";
    const r = document.createRange();
    for (let k = 0; k < t.length; k++) {
      r.setStart(t, k); r.setEnd(t, k + 1);
      const b = r.getBoundingClientRect();
      if (x >= b.left && x < b.right) return t.data[k];
    }
    return "";
  }
  function onClick(e) {
    const k = e.target.closest && e.target.closest(".cg > [data-sbt]");
    if (!k) return;
    e.stopPropagation();                  // never pins the row
    e.preventDefault();
    const c = cur(), row = k.closest(".row[data-i]");
    if (!c || !row || row.classList.contains("sd-ref")) return;
    const idx = c.M ? c.M.idxOf[+row.dataset.i] : null;
    if (idx == null) return;
    const t = k.dataset.sbt, sb = String(k.dataset.sb || "");
    // Only w03-style cells list scoreboards: the digits of ¬25 are the ones left out (ctrlwait.js), so they pick the whole mask.
    const d = t === "wait" && /^w\d/.test(k.textContent) ? charAt(k, e.clientX) : "";
    const pick = /^[0-5]$/.test(d) && sb.includes(d) ? d : sb;
    if (FOCUS && FOCUS.flow === c.flow && FOCUS.at === idx && FOCUS.chip.t === t && FOCUS.chip.pick === pick) {
      clear(); return;                    // the same chip again: off
    }
    const sbs = [...pick].map(Number).filter((n) => n >= 0 && n < 6);
    if (!sbs.length) return;
    set({ flow: c.flow, insns: c.insns, kind: t === "wait" ? "wait" : "set", at: idx, sbs,
          chip: { t, sb, pick }, tok: ++TOK, st: "wait", plan: null, queuesAbsent: null, err: null });
    ask(c);
  }
  function wire() {
    const L = listing();
    if (!L || L.dataset.sbfWired) return;
    L.dataset.sbfWired = "1";
    L.addEventListener("click", onClick);
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && FOCUS && !e.defaultPrevented) clear();
  });
  // every paint re-marks its rows; another listing drops the focus
  if (window.RowWin && RowWin.onPaint) RowWin.onPaint((host) => {
    if (!host || host.id !== "sass") return;
    wire();
    const c = cur();
    if (FOCUS && (!c || c.flow !== FOCUS.flow)) { set(null); return; }
    if (FOCUS) paint();
  });
  if (window.SassCols && SassCols.onPlan) SassCols.onPlan((base) => {
    wire();
    if (FOCUS && (!base || base.flow !== FOCUS.flow)) set(null);
    else if (FOCUS) { paint(); place(); }
  });
  wire();

  window.SbFocus = {
    // st: "wait" while the serve walks, then "ok" (plan, and queuesAbsent: why a wait lights its setters only) or "err"
    state: () => (FOCUS ? { kind: FOCUS.kind, at: FOCUS.at, sbs: FOCUS.sbs.slice(), st: FOCUS.st, plan: FOCUS.plan,
                            queuesAbsent: FOCUS.queuesAbsent } : null),
    clear,
  };
})();
