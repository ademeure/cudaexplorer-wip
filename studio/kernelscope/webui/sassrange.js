"use strict";
// The SASS footer's range readout (docs/CHROME.md "SASS footer"): with one row selected, hovering another sums the rows
// between, both included: "#11 → the reported case · 17 insns · 64 stall cy · SB waits 3 global load · 2 other". Stall cycles are
// the control words' stall fields (not a measurement); waits are wait-mask bits classed by the rows that armed the
// scoreboard. The serve says each row's share (sassrange.py row_facts, through sasspane.js, asked once per listing),
// and this file adds them up and words them, so a hover asks nothing. With the bank column's answer on screen the
// tooltip adds bank-conflict cycles (its reply's bcy). Reads the sass-row-hover event, never the rows' DOM. The pure
// half runs in node (tests/js_sassrange_logic.mjs).
(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  // Either order, both ends included. facts: the serve's share of each row (null for a label, else [stall or null,
  // depbar, global, other, orphan]). pipe: the bank column's reply (sass_pipe@1), or null; a row whose bank cycles it
  // does not know (bcy null) is counted apart, never summed as 0.
  function rangeStats(insns, facts, a, b, pipe) {
    insns = Array.isArray(insns) ? insns : [];
    const lo = Math.max(0, Math.min(a, b)), hi = Math.min(insns.length - 1, Math.max(a, b));
    const st = { lo, hi, insns: 0, labels: 0, stall: 0, noCtrl: 0, lastStall: null,
                 waits: { global: 0, other: 0, orphan: 0 }, depbar: 0, bank: null };
    const P = pipe && pipe.schema === "kernelscope/sass_pipe@1" && Array.isArray(pipe.bcy) &&
      (Array.isArray(pipe.be) || pipe.bank === null) ? pipe : null;
    if (P) st.bank = { stall: 0, rows: 0, unknown: 0 };
    // the serve's reason, minus its list of the laws on hand
    if (P && P.bank === null) st.bank.absent = String(P.bank_absent || "no bank data for this listing").replace(/ \(laws: [^)]*\)/, "");
    for (let i = lo; i <= hi; i++) {
      const ins = insns[i], f = facts[i];
      if (!ins) continue;
      if (f == null) { st.labels++; continue; }
      st.insns++;
      st.depbar += f[1];
      if (P && Number.isInteger(ins.idx) && ins.idx >= 0 && ins.idx < P.n) {
        const s = P.bcy[ins.idx];
        if (s == null) st.bank.unknown++;
        else {
          st.bank.stall += s;
          if (s) st.bank.rows++;
        }
      }
      if (f[0] == null) { st.noCtrl++; st.lastStall = null; continue; }
      st.stall += f[0];
      st.lastStall = f[0];
      st.waits.global += f[2]; st.waits.other += f[3]; st.waits.orphan += f[4];
    }
    if (st.bank) st.bank.stall = Math.round(st.bank.stall * 100) / 100;
    return st;
  }

  const plural = (n, one, many) => `${n} ${n === 1 ? one : (many || one + "s")}`;
  // `label(i)`: how the pane names row i (or 0x00b0)
  function rangeText(st, label) {
    const a = label(st.lo), b = label(st.hi), w = st.waits;
    const stallTxt = (st.noCtrl ? "≥" : "") + st.stall;
    const face = [`${a} → ${b}`, plural(st.insns, "inst", "inst"), `${stallTxt} stall cy`,
                  `SB waits ${w.global} global load · ${w.other} other`];
    const html = `<span class="sr-ends">${esc(a)} → ${esc(b)}</span>` +
      ` <span class="sr-dot">·</span> <b>${st.insns}</b> inst` +
      ` <span class="sr-dot">·</span> <b>${esc(stallTxt)}</b> stall cy` +
      ` <span class="sr-dot">·</span> SB waits <b>${w.global}</b> global load <span class="sr-dot">·</span> <b>${w.other}</b> other`;
    // The tooltip defines what the face counts; it does not repeat it.
    const L = [`From ${a} to ${b}, both included` +
      (st.labels ? `; ${plural(st.labels, "label")} not counted.` : ".")];
    let s = "Stall cycles: the control word's stall field (S in the ctrl column), summed.";
    if (st.lastStall != null && st.insns > 1)
      s += ` The rows above ${b} give ${st.stall - st.lastStall} of them; ${b}'s own stall comes after it.`;
    if (st.noCtrl) s += ` ${plural(st.noCtrl, "row")} ha${st.noCtrl === 1 ? "s" : "ve"} no control word and add nothing.`;
    L.push(s);
    L.push("A floor, not a time: a stall of 0 or 1 still takes cycles to issue, and scoreboard waits, " +
      "yields, bank conflicts and other warps add more.");
    let t = "SB waits: the wait-mask bits (w in the ctrl column), each classed by the rows that armed " +
      "its scoreboard, in program order. Global load: LDG, LD, LDGSTS or TMA.";
    if (w.orphan) t += ` ${w.orphan} of the other ${w.orphan === 1 ? "has" : "have"} no producer earlier in program order.`;
    L.push(t);
    if (st.depbar) L.push(`${plural(st.depbar, "DEPBAR row")}: counted waits, not in the wait mask.`);
    if (st.bank) {
      // rows whose bank cycles are unknown add nothing to the sum: it is then a lower bound
      const u = st.bank.unknown;
      const sum = st.bank.stall ? `${u ? "≥" : ""}+${st.bank.stall} cy` : u ? "unknown" : "no cycles";
      let k = `Bank conflicts: ${sum} ` +
        `(the bank column's cycles for these rows, one warp).`;
      // a bank model that failed is an error and says so; a missing law, or no reason, is not one; any other
      // reason (a port map that did not load, say) is a setup error, said without its paths and ids
      if (st.bank.absent) k = /^the bank model failed\b/.test(st.bank.absent) ? `Bank conflicts: unknown, because ${st.bank.absent}.`
        : /^no register-bank law\b/.test(st.bank.absent) ? "Bank conflicts: unknown, because there are no bank rules for this arch."
        : /^no bank data\b/.test(st.bank.absent) ? "Bank conflicts: unknown, because this listing has no bank data."
        : "Bank conflicts: unknown, because the bank model is unavailable.";
      else if (u) k += ` ${plural(u, "row")} with unknown bank cycles: not counted as 0, so the real cost can only be higher.`;
      L.push(k);
    }
    return { text: face.join(" · "), html, title: L.join("\n") };
  }
  const api = { rangeStats, rangeText };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  if (typeof window === "undefined" || typeof document === "undefined") return;

  // ------------------------------------------------------------- DOM half
  let LAST = null;           // the last sass-row-hover detail
  let SHOWN = null;          // the listing the readout on screen describes
  let hideTimer = 0;
  function el() {
    const foot = document.getElementById("sassFoot");
    if (!foot) return null;
    let r = document.getElementById("sassFootRange");
    if (!r) {
      r = document.createElement("div");
      r.id = "sassFootRange"; r.className = "sf-range"; r.hidden = true;
      r.dataset.tip = "info";
      const src = document.getElementById("sassFootSrc");
      foot.insertBefore(r, src ? src.nextSibling : foot.firstChild);
    }
    return r;
  }
  function label(insns, i) {
    const ins = insns[i] || {};
    if (window.KSettings && KSettings.get("sass.instructionNumbers") === false)
      return "0x" + ((ins.addr || 0) >>> 0).toString(16).padStart(4, "0");
    const n = Number.isInteger(ins.idx) ? ins.idx + 1
      : (window.Panes && Panes.instructionNumber ? Panes.instructionNumber(insns, i) : i + 1);
    return "#" + n;
  }
  function hide() {
    const r = document.getElementById("sassFootRange");
    if (r && !r.hidden) {
      r.hidden = true;
      r.removeAttribute("title"); r.removeAttribute("data-kstip");
    }
  }
  function paint() {
    clearTimeout(hideTimer);
    const d = LAST;
    const insns = window.AppLive && AppLive.sassRows ? AppLive.sassRows() : null;
    if (!d || d.selected == null || d.row == null || d.row === d.selected || !Array.isArray(insns)) {
      // The pointer went down to read the numbers: they stay while it is there.
      const foot = document.getElementById("sassFoot");
      if (d && d.selected != null && d.row == null && d.listing === SHOWN) {
        hideTimer = setTimeout(() => {
          if (!(foot && foot.matches(":hover")) || (LAST && LAST.selected == null)) hide();
        }, 0);
        return;
      }
      hide();
      return;
    }
    const r = el();
    if (!r) return;
    const cur = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    const flow = cur && cur.flow ? cur.flow : null;
    // the serve's per-row shares, asked with the listing while the bytes column draws, else here at the first readout
    // (rows with no flow ask here too); a late answer paints the readout for the selection and hover it finds
    // (kscope:sass-pane)
    const ans = window.SassPane ? SassPane.answer(flow, insns) : null;
    if (!ans) {
      const e = window.SassPane ? SassPane.ask(flow, insns) : null;
      // a listing too big to post is never asked: the readout says so where its sums would be
      if (!e || e.code !== "too_large") { hide(); return; }
      const a = esc(label(insns, Math.min(d.selected, d.row))), b = esc(label(insns, Math.max(d.selected, d.row)));
      place(r);
      r.innerHTML = `<span class="sr-ends">${a} → ${b}</span> <span class="sr-dot">·</span> not summed: ${esc(e.err)}`;
      r.hidden = false;
      r.setAttribute(r.hasAttribute("data-kstip") ? "data-kstip" : "title", `Not summed: ${e.err}.`);
      SHOWN = d.listing;
      return;
    }
    const be = flow && window.SassBank && SassBank.entry ? SassBank.entry(flow) : null;
    const st = rangeStats(insns, ans.range, d.selected, d.row, be && be.st === "ok" ? be.res : null);
    const t = rangeText(st, (i) => label(insns, i));
    place(r);
    r.innerHTML = t.html;
    r.hidden = false;
    // a readout that still does not fit ends in an ellipsis and says the rest in its tip
    const tip = r.scrollWidth > r.clientWidth + 1 ? t.text + "\n\n" + t.title : t.title;
    r.setAttribute(r.hasAttribute("data-kstip") ? "data-kstip" : "title", tip);
    SHOWN = d.listing;
  }
  function place(r) {
    // Over the register view's first line: nothing in the footer moves.
    const src = document.getElementById("sassFootSrc");
    const foot = document.getElementById("sassFoot");
    const fr = foot ? foot.getBoundingClientRect() : null;
    const srcX = src ? src.offsetLeft + src.offsetWidth + 8 : 0;
    // With the SM pipeline view open, above the view on the listing's bottom edge, fixed to the view's live rect.
    const pipeV = document.getElementById("sassPipe");
    const pr = pipeV && !pipeV.hidden && pipeV.getClientRects().length ? pipeV.getBoundingClientRect() : null;
    if (pr && fr) {
      watchPipe(pipeV);
      const h = r.offsetHeight || 28;
      r.style.position = "fixed";
      r.style.zIndex = "5";
      // The pointer goes through it to the rows under it.
      r.style.pointerEvents = "none";
      r.style.top = Math.max(0, pr.top - h - 2) + "px";
      r.style.left = (fr.left + srcX) + "px";
      r.style.right = Math.max(0, Math.ceil(innerWidth - fr.right) + 10) + "px";
    } else {
      r.style.position = ""; r.style.zIndex = ""; r.style.top = ""; r.style.pointerEvents = "";
      r.style.left = src ? srcX + "px" : "";
      // It ends before the register view's controls, or text ran under them with no ellipsis.
      const ctl = foot ? foot.querySelector("#livebar .lv-ctl") : null;
      const cr = ctl ? ctl.getBoundingClientRect() : null;
      // only controls on the readout's own line (the all-registers head wraps them below)
      r.style.right = cr && cr.width > 0 && cr.top - fr.top < 28
        ? Math.max(10, Math.ceil(fr.right - cr.left) + 6) + "px" : "";
    }
  }
  // The view's grip, or its Keys fold, resizes it while a readout is up. A readout held while the pointer reads it
  // in the footer (LAST.row null) follows too, or the grown view's head ran under it.
  let pipeRO = null, pipeSeen = null;
  function watchPipe(el) {
    if (pipeSeen === el || typeof ResizeObserver === "undefined") return;
    if (!pipeRO) pipeRO = new ResizeObserver(() => {
      const r = document.getElementById("sassFootRange");
      if (r && !r.hidden && LAST && LAST.row == null) place(r);
      else refresh();
    });
    if (pipeSeen) pipeRO.unobserve(pipeSeen);
    pipeRO.observe(el); pipeSeen = el;
  }
  document.addEventListener("sass-row-hover", (e) => { LAST = e && e.detail ? e.detail : null; paint(); });
  // Follows a bank answer landing and the row numbering.
  const refresh = () => {
    const r = document.getElementById("sassFootRange");
    if (r && !r.hidden && LAST && LAST.selected != null && LAST.row != null) paint();
  };
  document.addEventListener("kscope:sass-banks", refresh);
  // the serve's answer came: a readout waits for it whenever a row is selected and another hovered, shown or not
  document.addEventListener("kscope:sass-pane", () => {
    if (LAST && LAST.selected != null && LAST.row != null && LAST.row !== LAST.selected) paint();
  });
  if (window.KSettings && KSettings.on) KSettings.on("sass.instructionNumbers", refresh);
  const footLeave = () => {
    const foot = document.getElementById("sassFoot");
    if (foot && !foot.dataset.srWired) {
      foot.dataset.srWired = "1";
      foot.addEventListener("mouseleave", () => { if (!LAST || LAST.row == null) hide(); });
    }
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", footLeave);
  else footLeave();

  window.SassRange = Object.assign({ state: () => LAST }, api);
})();
