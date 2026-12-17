"use strict";
// The SASS pane's `lat` column (docs/SASS_COLUMNS.md "The lat column"), off by default. Each row shows the cycles
// from its own issue to the next instruction's in the SM Latency Model's one-warp walk, under the SM Latency Model's
// settings of the moment (global-load cycles, stall hides), so a row's number stands beside the stall count that covers
// it and the long waits stand out where latency goes. It reads the one answer the SM Latency Model and the bank column
// share (SassPipe.peek / demand, keyed on the listing and those settings): it asks the serve only when neither has asked
// already, never holds the listing's draw, and does nothing at all while it is off. Its words are the model's own
// (SassPipeModel whyOf, tWords, memLine).
// A second mode, off by default, shows the running total instead: the cycles from the walk's start to the row's issue,
// which is the walk's issue cycle of the row, since the gaps of the rows above add up to it.
(function () {
  if (typeof window === "undefined" || !window.SassCols) return;
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const ID = "lat";
  // The SM Latency Model's request settings: a change is another answer.
  const HIDES = "sass.pipe.bankStallHides";
  const REQ_SETTINGS = [HIDES, "sass.pipe.memCycles"];
  // A wait at least this share of the walk's cycles is drawn bold.
  const HOT_SHARE = 0.1;
  const MIN_CH = 4;            // the cell's narrowest width in characters, as wide as `9999`
  // Off: each row's own cycles. On: the running total. The header's label and the columns menu switch it.
  const SUM = "sass.latSum";
  const KS = window.KSettings;
  if (KS && KS.define) KS.define({ id: SUM, cat: "sass", group: "Layers", page: "index", type: "bool", default: false,
    hidden: true, label: "Column lat: total so far",
    help: "The lat column shows the cycles from the start of the SM Latency Model's walk to each row, not each row's own." });
  const sumOn = () => { try { return !!(KS && KS.get && KS.get(SUM) === true); } catch (e) { return false; } };
  const mode = () => (sumOn() ? "sum" : "gap");
  const model = () => window.SassPipeModel || null;
  const pipe = () => (window.SassPipe && SassPipe.demand ? SassPipe : null);

  // /api/status `sass_pipe`, read through PanesBase: null while the first read is out. A listing drawn before the
  // status left the column out, so once the status lands a shown column draws the listing again.
  let PROBING = false;
  function caps() {
    const B = window.PanesBase;
    const st = B && B.statusSync ? B.statusSync() : null;
    if (st === undefined) {
      if (!PROBING && B.probeStatus) {
        PROBING = true;
        B.probeStatus().then(() => (SassCols.isOn(ID) ? repaint() : SassCols.refresh()), () => {});
      }
      return null;
    }
    const sp = st && st.sass_pipe;
    return sp && sp.available === true ? sp
      : { available: false, why: st ? "this serve has no SM Latency Model" : "the serve's status did not answer" };
  }

  // Flow object -> the rows the pane drew it with (the SM Latency Model's request is built from both).
  const ROWS = new WeakMap();
  function entryOf(flow, ask) {
    const P = pipe(), insns = flow ? ROWS.get(flow) : null;
    if (!P || !insns) return null;
    return ask ? P.demand(flow, insns) : P.peek(flow, insns);
  }
  function onScreen() {
    const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    return c && c.flow ? c.flow : null;
  }
  // The column is in the listing on screen (drawn, not left out for want of data or in the SASS edit mode).
  const drawn = () => !!(SassCols.shown && SassCols.shown().includes(ID));

  // A landed answer for the listing on screen redraws the rows; so does a new setting, once it is asked for.
  document.addEventListener("kscope:sass-pipe", (ev) => {
    if (!SassCols.isOn(ID) || !drawn() || (ev && ev.detail && ev.detail.head)) return;
    const e = entryOf(onScreen(), false);
    if (e && e.st !== "wait" && !(ev && ev.detail && ev.detail.key !== e.key)) repaint();
  });
  // sasspipe.js loads after this file and defines those settings.
  function listen() {
    if (!(window.KSettings && KSettings.on)) return;
    for (const id of REQ_SETTINGS) {
      try {
        KSettings.on(id, () => {
          if (!SassCols.isOn(ID) || !drawn()) return;
          entryOf(onScreen(), true);
          repaint();
        });
      } catch (e) { /* a page without the SM Latency Model */ }
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", listen, { once: true });
  else setTimeout(listen, 0);

  // The list view redraws its rows on screen; the blocks view, which keeps every row drawn, renders again.
  let RAF = 0;
  function repaint() {
    if (RAF) return;
    const run = () => {
      RAF = 0;
      const pane = document.getElementById("sassPane");
      if (pane && pane.classList.contains("sass-editing")) return;   // the next render uses it
      const flow = onScreen();
      if (!flow) return;
      try {
        const host = document.getElementById("sass");
        const w = host && host.querySelector(".sc-lat") && window.RowWin ? RowWin.of(host) : null;
        if (w) { fit(flow); w.invalidate(); SassCols.refresh(); return; }
        if (typeof window.renderSass === "function") window.renderSass();
      } catch (e) { console.error("[sasslat] repaint", e); }
    };
    RAF = typeof requestAnimationFrame === "function" ? requestAnimationFrame(run) : (setTimeout(run, 0), 1);
  }

  // ------------------------------------------------ the cells
  // Per answer and mode: each row's text (a ≥ / ~ mark, then the number) and the widest of them. In the per-row mode
  // the mark is drawn once, on the first row whose gap ends at a cycle that is a lower bound or an estimate; every
  // later row carries the same doubt, which its hover says. A running total carries every doubt above it, so there
  // each row shows its mark.
  const FACES = new WeakMap();
  function faces(M, m) {
    let f = FACES.get(m.R);
    if (f) return f;
    const G = M.issueGaps(m), gap = new Array(m.n).fill(null), sum = new Array(m.n).fill(null);
    let wGap = MIN_CH, wSum = MIN_CH, drawn = "";
    for (let i = 0; i < m.n; i++) {
      if (m.R.t[i] < 0 || (m.R.flags[i] & M.F_UNREACHABLE)) continue;
      sum[i] = { mark: M.tMark(m, i), n: String(m.R.t[i]) };
      wSum = Math.max(wSum, sum[i].mark.length + sum[i].n.length);
      if (G.next[i] < 0) continue;
      gap[i] = { mark: [...M.tMark(m, G.next[i])].filter((c) => !drawn.includes(c)).join(""), n: String(G.gap[i]) };
      drawn += gap[i].mark;
      wGap = Math.max(wGap, gap[i].mark.length + gap[i].n.length);
    }
    FACES.set(m.R, (f = { gap: { text: gap, widest: wGap }, sum: { text: sum, widest: wSum } }));
    return f;
  }
  // The cell is as wide as the answer's widest text, set before the rows paint (as sassflow.js fits its columns).
  function fit(flow) {
    const host = document.getElementById("sass"), e = flow ? entryOf(flow, false) : null, M = model();
    if (!host) return;
    const ch = e && e.st === "ok" && M ? faces(M, M.model(e))[mode()].widest : MIN_CH;
    if (host.style.getPropertyValue("--sc-lat-ch") !== String(ch)) host.style.setProperty("--sc-lat-ch", String(ch));
  }

  const ONE_LINE = "One warp's walk with one fixed global-load latency: a model, not a measurement.";
  const blankCell = (extra) => `<span class="sc-cell sc-lat${extra || ""}"></span>`;
  const unknownCell = (why) => `<span class="sc-cell sc-lat lt-unk" title="${esc(why)}">?</span>`;
  // A long function's refusal names the bank column, which asks the same whole answer: this column says it of itself.
  function errText(e) {
    const err = e.err || {};
    const hint = err.code === "needs_section" ? "the lat column reads the whole function" : err.hint;
    return "lat: unknown — " + (err.error || "no answer") + (hint ? "\n" + hint : "");
  }
  // The walk charged the next row only this one's gap: its stall count, or an issue rule on top of it. That row did not
  // wait, unless it waits on a barrier whose release the walk does not know.
  function gapWords(M, m, i, q, gap) {
    const s = m.R.stall[i];
    return `${M.rowNo(q)} ` + (m.R.flags[q] & M.F_WAIT_UNKNOWN ? "waits for an unknown time, so this counts"
      : "did not wait:") + " only this row's own issue gap (" + (gap === s ? `its stall ${s})`
      : `stall ${s}; an issue rule such as IMAD.WIDE's hold, a raw-yield-0 cycle or 64-bit issue slots makes it ${gap})`);
  }

  function cell(ctx) {
    const idx = ctx.idx, flow = ctx.flow, M = model();
    if (idx == null || !flow || !M) return blankCell();
    const e = entryOf(flow, false);
    if (!e || e.st === "wait") return blankCell(e ? " lt-wait" : "");
    if (e.st === "err") return unknownCell(errText(e));
    // A whole answer has no section, so model() numbers its rows as the listing does (a section is only ever asked
    // for a function too long for a whole answer, which is then refused above).
    const m = M.model(e), R = m.R;
    if (!(idx >= 0 && idx < R.n)) return unknownCell("lat: this row is not in the SM Latency Model's answer");
    if (R.flags[idx] & M.F_UNREACHABLE) return `<span class="sc-cell sc-lat" title="${esc(M.neverWords())}" data-tip="row"></span>`;
    const sum = sumOn(), G = M.issueGaps(m), F = faces(M, m)[sum ? "sum" : "gap"].text[idx], q = G.next[idx];
    if (R.t[idx] < 0) return blankCell();
    const no = M.rowNo(idx), at = `cycle ${M.tMark(m, idx)}${R.t[idx]}`, gap = G.gap[idx], L = [];
    if (sum) L.push(`Σ lat ${F.mark}${F.n}: ${no} issues at ${at} of the one-warp walk, the lat of the rows above it added up`);
    if (q >= 0) {
      const why = M.whyOf(m, q, M.rowNo(q));
      L.push(`lat ${gap}: ${gap} cycle${gap === 1 ? "" : "s"} from ${no}'s issue` +
        (sum ? "" : `, at ${at} of the one-warp walk,`) + ` to ${M.rowNo(q)}'s`);
      L.push(G.waited[idx] ? `${M.rowNo(q)} held by: ` + (why.long || why.text) : gapWords(M, m, idx, q, gap));
    } else L.push(`${no} is the walk's last row, at ${at}: no instruction issues after it`);
    // a total and the last row rest on this row's cycle, a gap on the next row's, which carries every doubt of this one's
    const own = sum || q < 0;
    if (own) L.push(...M.tWords(m, idx));
    else for (const w of M.tWords(m, q, "it")) L.push(`${M.rowNo(q)}'s cycle is ${w}`);
    L.push(ONE_LINE);
    const tip = ` title="${esc(L.join("\n"))}"` + (M.tMark(m, own ? idx : q) ? "" : ' data-tip="row"');
    if (!F) return `<span class="sc-cell sc-lat"${tip}></span>`;
    const hot = G.waited[idx] && G.total > 0 && gap >= HOT_SHARE * G.total;
    const cls = "sc-cell sc-lat " + (G.waited[idx] ? "lt-w" : "lt-q") + (hot ? " lt-hot" : "");
    return `<span class="${cls}"${tip}>` +
      (F.mark ? `<span class="lt-m">${esc(F.mark)}</span>` : "") + F.n + `</span>`;
  }

  // ------------------------------------------------ the header + its key
  // Only limits that hold for pipemodel.py's one-warp walk (docs/PIPELINE_VIEW.md "The model").
  const KEY_HEAD = "Cycles from this instruction's issue to the next one's, in the SM Latency Model's walk of one " +
    "warp, at the SM Latency Model's current settings. It equals the stall count on the same row when that stall is " +
    "all that holds the next instruction. Only really useful for code limited by latency. " +
    "Click the label for the total so far.";
  const KEY_HEAD_SUM = "Σ lat: cycles from the start of the SM Latency Model's one-warp walk to this instruction's issue, " +
    "the lat of the rows above it added up, at the SM Latency Model's current settings. The walk reads straight " +
    "down as if no branch were taken, so a loop's body counts once and the rows a branch would skip count too. The colours still mark " +
    "the rows whose next instruction waited. Click the label for each row's own cycles.";
  const PARTS = [
    { sel: null, sample: "4", cls: "lt-q", name: "no wait",
      text: "the next instruction was held only by this row's own issue gap: its stall count, or an issue rule such as " +
        "IMAD.WIDE's hold" },
    { sel: null, sample: "412", cls: "lt-w", name: "a wait",
      text: "the next instruction waited for a result, a pipe, a register bank or a control-flow instruction's own cost " +
        "(hover a cell for which)" },
    { sel: null, sample: "412", cls: "lt-w lt-hot", name: "bold", text: "a wait of a tenth or more of the walk" },
    { sel: null, sample: "≥", cls: "lt-m", name: "lower bound",
      text: "an unknown cost here: the walk's cycles from the next row on are lower bounds" },
    { sel: null, sample: "~", cls: "lt-m", name: "estimate",
      text: "an estimated latency here: the walk's cycles from the next row on are estimates" },
    { sel: null, sample: "", cls: "", name: "one warp",
      text: "its instructions alone: no other warp competes for issue, pipes or memory, or runs during a wait to hide it" },
    { sel: null, sample: "", cls: "", name: "memory",
      text: "every global load takes one fixed latency for its width: no caches, misses, coalescing, bandwidth or contention" },
    { sel: null, sample: "", cls: "", name: "branches",
      text: "read top to bottom as if no branch were taken, so a loop's body counts once and a branch's own lat runs to " +
        "the row listed below it" },
    { sel: null, sample: "", cls: "", name: "not measured", text: "a model: the wait column shows what ktime measured, on the row that waited" },
    { sel: null, sample: "", cls: "", name: "misleads",
      text: "for code bound by throughput or bandwidth across many warps: it times only this warp's own use of each pipe" },
  ];
  // The register banks' line follows the stall-hides setting the answer was asked under: off (the default), a read
  // drains only on this warp's issue cycles, as if other warps took its stalls (docs/PIPELINE_VIEW.md "The model").
  // An answer with no bank data (no register-bank law for its arch) charged no bank cycles at all, and says why.
  function banksPart(R, M) {
    if (R && R.bank == null) return { sel: null, sample: "", cls: "", name: "banks",
      text: `no bank data (${(M && M.lawsCut(R.bank_absent)) || "no register-bank law for " + R.arch}): ` +
        "the walk charged no cycles for register-bank reads, so no gap includes them" };
    let on = false;
    try { on = !!(window.KSettings && KSettings.get && KSettings.get(HIDES) === true); } catch (e) { on = false; }
    return { sel: null, sample: "", cls: "", name: "banks", text: on
      ? "a stall may hide this warp's register-bank reads (the SM Latency Model's stall hides is on: one warp alone)"
      : "register-bank reads drain only on this warp's issue cycles, as if other warps took its stalls " +
        "(the SM Latency Model's stall hides is off)" };
  }
  // The lines that read differently in the total mode, where a mark stands on every row from the doubt on.
  const SUM_PARTS = {
    "lower bound": "an unknown cost on this row or one above it: this total and every later one are lower bounds",
    "estimate": "an estimated latency on this row or one above it: this total and every later one are estimates",
    "branches": "read top to bottom as if no branch were taken, so a loop's body counts once and the rows a branch would skip " +
      "count too",
  };
  // The key names the answer's own global-load latency and arch.
  function parts(e) {
    const R = e && e.st === "ok" ? e.res : null, M = model(), sum = sumOn();
    const out = PARTS.map((p) => (p.name === "memory" && R && M ? Object.assign({}, p, { text: p.text + ". " + M.memLine(R) })
      : sum && SUM_PARTS[p.name] ? Object.assign({}, p, { text: SUM_PARTS[p.name] })
      : p));
    out.splice(out.findIndex((p) => p.name === "memory") + 1, 0, banksPart(R, M));
    if (R && R.calibration === "uncalibrated")
      out.push({ sel: null, sample: "", cls: "", name: R.arch, text: "no measured timing law for this arch: rougher still" });
    return out;
  }

  SassCols.register({
    id: ID, label: "lat", order: 92, defaultOn: false,       // directly left of S/Y (95), right of pipe (90)
    title: "Cycles from this instruction's issue to the next one's in the SM Latency Model's one-warp walk: " +
      "a model for latency-bound code, not a measurement",
    note: "SM Latency Model: one-warp issue gaps",
    hint: "Cycles to the next issue in the SM Latency Model's one-warp walk (a model, not a measurement)",
    sel: ".sc-lat",
    parts: PARTS,
    keyTitle: KEY_HEAD,
    watch: [SUM],
    // the label switches each row's own cycles and the total so far; the key (keyTitle) says which is shown
    flip: { get: sumOn, set: (on) => KS && KS.set && KS.set(SUM, !!on) },
    options: { get: mode, set: (k) => KS && KS.set && KS.set(SUM, k === "sum"),
               list: [["gap", "per row"], ["sum", "total so far"]] },
    available(flow, opts) {
      if (!flow || !Array.isArray(flow.rw)) return false;
      const c = caps();
      if (!c || c.available === false) return false;
      // Only a shown column asks; the bank column and the SM Latency Model ask the same answer.
      if (opts && Array.isArray(opts.insns)) {
        ROWS.set(flow, opts.insns);
        if (SassCols.isOn(ID)) { entryOf(flow, true); fit(flow); }
      }
      return true;
    },
    why(flow) {
      if (!flow || !Array.isArray(flow.rw)) return "this listing has no register read marks";
      const c = caps();
      return !c ? "waiting for the serve's status" : c.why || "no SM Latency Model on this serve";
    },
    header(ctx) {
      const f = onScreen(), e = f ? entryOf(f, false) : null;
      ctx.col.parts = parts(e);
      ctx.col.keyTitle = sumOn() ? KEY_HEAD_SUM : KEY_HEAD;
      // the dotted underline that says a click flips it (sasscols.css .sc-flipword)
      return `<span class="sc-flipword">${sumOn() ? "Σ lat" : "lat"}</span>`;
    },
    cell,
    refCell: () => blankCell(" sc-blank"),
    blank: () => blankCell(" sc-blank"),
  });

  window.SassLat = {
    // tests + console: the answer the column reads for a listing (the SM Latency Model's entry), or null
    entry: (flow) => entryOf(flow, false),
  };
})();
