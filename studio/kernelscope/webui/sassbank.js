"use strict";
// The SASS pane's bank column (docs/PIPELINE_VIEW.md "The bank column"): per fixed-latency row `<n>+<m>`, the
// register-file reads per bank parity after the reuse cache (pipebank.py be/bo), both always shown so the form never
// changes shape; `·` for a side with no count; nothing on a variable-latency row. Counts take their class colour;
// the hover is SassPipe.bankTip. The answer is the pipeline view's (SassPipe.demand), one per listing, asked only for an
// arch with a bank law and only while shown. Fail closed: a refusal or malformed reply is `?` on every row, but for the
// preview's own refusal of a read it does not hold, which leaves the cells blank and says so in the key (notInPreview).
// A new listing's first rows are asked first and replaced by the whole answer (pipe_ops.py head).
(function () {
  if (typeof window === "undefined" || !window.SassCols) return;
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const ID = "bank";
  const HEAD_MIN = 100, HEAD_MAX = 1000;
  // The pipeline view's request settings: a change is another answer.
  const REQ_SETTINGS = ["sass.pipe.bankStallHides", "sass.pipe.memCycles"];

  // ------------------------------------------------ the serve's laws
  // /api/status `sass_pipe`: {available, laws: [arch], ...}, plus `sass_banks`'s own entries (`bankLaws`) and
  // `bankAll` when it has a shared law (every SM arch has a bank law then). undefined = not asked yet, null = asking.
  let CAPS;
  function caps() {
    if (CAPS !== undefined) return CAPS;
    CAPS = null;
    const probe = window.Panes && Panes.probeStatus ? Panes.probeStatus() : null;
    Promise.resolve(probe).then((st) => {
      const sp = st && st.sass_pipe, sb = st && st.sass_banks;
      CAPS = sp && Array.isArray(sp.laws)
        ? Object.assign({}, sp, { bankLaws: sb && Array.isArray(sb.laws) ? sb.laws : [],
          bankAll: !!(sb && sb.shared && sb.shared.law && !sb.shared.refused) })
        : { available: false, laws: [], why: st ? "this serve has no pipeline model" : "it needs the CUDA Explorer serve" };
    }, () => {
      CAPS = { available: false, laws: [], why: "the serve's status did not answer" };
    }).then(() => {
      // the plan asked before the answer: draw the column now if it applies
      if (lawFor(arch())) repaint(); else SassCols.refresh();
    });
    return CAPS;
  }
  const canon = (a) => {
    const m = /^sm_?(\d+[a-z]?)$/.exec(String(a == null ? "" : a).trim().toLowerCase());
    return m ? "sm_" + m[1] : null;
  };
  function arch() {
    try { return canon(window.AppLive && AppLive.arch ? AppLive.arch() : null); }
    catch (e) { return null; }
  }
  const lawFor = (a) => !!(a && CAPS && CAPS.available !== false && Array.isArray(CAPS.laws) &&
    (CAPS.bankAll || (CAPS.bankLaws || []).includes(a)));

  // Flow object -> the rows the pane drew it with.
  const ROWS = new WeakMap();
  const pipe = () => (window.SassPipe && SassPipe.demand ? SassPipe : null);
  function entryOf(flow, ask) {
    const P = pipe(), insns = flow ? ROWS.get(flow) : null;
    if (!P || !insns) return null;
    return ask ? P.demand(flow, insns) : P.peek(flow, insns);
  }
  // Fixed per flow object so every ask names the same head.
  const HEADK = new WeakMap();
  function headRows(flow) {
    let k = HEADK.get(flow);
    if (k) return k;
    k = windowHead();
    HEADK.set(flow, k);
    return k;
  }
  // The window's height: a pane's own would force a layout mid-render.
  function windowHead() {
    const h = window.innerHeight || 0;
    const vis = h > 0 ? Math.ceil(h / 12) + 16 : 0;
    return Math.max(HEAD_MIN, Math.min(HEAD_MAX, Math.ceil(vis / 100) * 100));
  }
  function headOf(flow) {
    const P = pipe(), insns = flow ? ROWS.get(flow) : null, k = flow ? HEADK.get(flow) : null;
    return P && insns && k && P.peekHead ? P.peekHead(flow, insns, k) : null;
  }
  // Head first while no whole answer is asked yet.
  // head key -> the listing it was asked for: the pane may still show another listing while a new one is held
  const HEAD_OF = new Map();
  let WANTED = null;                   // the listing the pane last waited for (pending)
  function ask(flow) {
    const P = pipe(), insns = flow ? ROWS.get(flow) : null;
    if (!P || !insns) return;
    // A listing the head would cover whole asks the whole answer alone.
    if (!P.peek(flow, insns) && P.demandHead && flow.rw.length > headRows(flow)) {
      const h = P.demandHead(flow, insns, headRows(flow));
      if (h && h.st === "wait") {
        HEAD_OF.set(h.key, flow);
        while (HEAD_OF.size > 6) HEAD_OF.delete(HEAD_OF.keys().next().value);
        return;
      }
    }
    P.demand(flow, insns);
  }
  // A new listing's head can land while the pane still draws it with blank cells.
  function drawHead(flow, frames) {
    const run = () => {
      if (onScreen() === flow) {
        const h = headOf(flow), e = entryOf(flow, false);
        if (h && h.st !== "wait" && !(e && e.st === "ok")) repaint();
        return;
      }
      if (frames-- > 0) requestAnimationFrame(run);        // (another listing may still be up)
    };
    run();
  }
  // The whole answer once in (or refused), else the head.
  function shown(flow) {
    const e = flow ? entryOf(flow, false) : null;
    if (e && (e.st === "ok" || e.st === "err")) return e;
    const h = headOf(flow);
    return h && h.st === "ok" ? h : e || h;
  }
  function onScreen() {
    const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    return c && c.flow ? c.flow : null;
  }
  function current() {
    const f = onScreen();
    return f ? entryOf(f, false) : null;
  }
  // Only fixed-latency rows have bank counts, and an arch with no pipe catalog (sm_86) has no fixed-latency row,
  // so its whole answer would draw an empty column: the column steps aside and the columns menu says why. Scanned once
  // per answer.
  const EMPTY = new WeakMap();
  function noCatalogColumn(flow) {
    const e = flow ? entryOf(flow, false) : null, R = e && e.st === "ok" ? e.res : null;
    if (!R || R.catalog !== false || !Array.isArray(R.be)) return false;
    if (!EMPTY.has(R)) {
      let empty = true;
      for (let i = 0; i < R.n && empty; i++)
        empty = R.bfe[i] < 0 && R.bfo[i] < 0 && !(Array.isArray(R.btip) && R.btip[i] && R.btip[i].unknown);
      EMPTY.set(R, empty);
    }
    return EMPTY.get(R);
  }
  // The footer's range readout sums the whole one too (sassrange.js). A landed head asks the whole answer next.
  document.addEventListener("kscope:sass-pipe", (ev) => {
    if (ev && ev.detail && ev.detail.head) {
      // the whole answer is asked at once, for the listing the head answered
      const f = HEAD_OF.get(ev.detail.key) || onScreen();
      HEAD_OF.delete(ev.detail.key);
      if (!f || (f !== onScreen() && f !== WANTED)) return;
      if (SassCols.isOn(ID)) ask(f);
      drawHead(f, 240);
      return;
    }
    const e = current();
    if (!e || e.st === "wait") return;
    if (e.kt !== undefined) delete e.kt;
    repaint();
    document.dispatchEvent(new CustomEvent("kscope:sass-banks"));
  });
  // sasspipe.js loads after this file and defines those settings.
  function listen() {
    if (!(window.KSettings && KSettings.on)) return;
    for (const id of REQ_SETTINGS) {
      try { KSettings.on(id, () => repaint()); } catch (e) { /* a page without the view */ }
    }
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", listen, { once: true });
  else setTimeout(listen, 0);

  // Only this column's cells and key are redrawn in place: a full render cost 55 ms on 2k rows, 200 ms on 25k.
  // False when the column is not in the drawn plan yet.
  function patchCells() {
    const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    const host = document.getElementById("sass");
    if (!c || !c.flow || !host || !host.querySelector(".sc-bank")) return false;
    const w = window.RowWin && RowWin.of(host);
    if (w) { w.invalidate(); SassCols.refresh(); return true; }
    if (!c.M || !c.M.idxOf) return false;
    // The blocks view keeps every drawn row: on-screen rows first, the rest a chunk a task.
    const pass = PATCHES.begin(), x = SassCols.isExpanded(ID), flow = c.flow, M = c.M;
    const redo = (el) => {
      const idx = M.idxOf[+el.parentNode.dataset.i];
      el.outerHTML = cell({ idx: idx == null ? null : idx, flow, expanded: x });
    };
    const all = [...host.querySelectorAll(".row[data-i]:not(.sd-ref) > .sc-bank")];
    // Read every position before writing any cell: one layout.
    const vh = window.innerHeight || 0, now = [], rest = [];
    for (const el of all) {
      const r = el.getBoundingClientRect();
      (r.bottom >= 0 && r.top <= vh && r.height > 0 ? now : rest).push(el);
    }
    for (const el of now) redo(el);
    SassCols.refresh();
    // the rest right after, a chunk a task (a paint can come between; a scroll finds them done)
    const step = () => {
      if (!pass.live()) return;
      for (const el of rest.splice(0, 1000)) if (el.isConnected) redo(el);
      if (rest.length) setTimeout(step, 0);
    };
    if (rest.length) setTimeout(step, 0);
    return true;
  }
  const PATCHES = Panes.latest();   // the latest cell patch wins: the one before stops its remaining chunks
  let RAF = 0;
  function repaint() {
    if (RAF) return;
    const run = () => {
      RAF = 0;
      const pane = document.getElementById("sassPane");
      if (pane && pane.classList.contains("sass-editing")) return;   // the next render uses it
      if (!(window.SassFlow && SassFlow.current && SassFlow.current())) return;
      try {
        // a column that steps aside needs the listing drawn again, not its cells
        if (!noCatalogColumn(onScreen()) && patchCells()) return;
        if (typeof window.renderSass === "function") { window.renderSass(); return; }
        SassCols.refresh();
      } catch (e) { console.error("[sassbank] repaint", e); }
    };
    RAF = typeof requestAnimationFrame === "function" ? requestAnimationFrame(run) : (setTimeout(run, 0), 1);
  }

  // ------------------------------------------------ the cells
  const cellCls = (x) => "sc-cell sc-bank" + (x ? " bk-x" : "");
  const blankCell = (x, extra) => `<span class="${cellCls(x)}${extra || ""}"></span>`;
  const unknownCell = (x, why) => `<span class="${cellCls(x)} bk-unk" title="${esc(why)}">?</span>`;
  const errText = (e) => "Bank column: unknown — " + ((e.err && e.err.error) || "no answer") +
    (e.err && e.err.hint ? "\n" + e.err.hint : "");
  // A visitor's preview holds the pipeline model's answer for the shipped kernel alone, so the door refuses the one for
  // a build of the visitor's own with the preview's own refusal (preview.js). That is what the preview holds, not an
  // unknown: the cells stay blank, as for a listing with no bank data, and the key says why.
  const notInPreview = (e) => e.st === "err" && Panes.preview() && KPreview.refused(e.err);
  const clsOf = (R, c) => { const P = pipe(); const k = P ? P.bankCls(R, c) : ""; return k ? " " + k : ""; };

  function cell(ctx) {
    const x = !!ctx.expanded, idx = ctx.idx, flow = ctx.flow;
    if (idx == null || !flow) return blankCell(x);
    const e = entryOf(flow, false);
    // a refused whole answer is `?` on every row, head or not, but the preview's own refusal is blank (notInPreview)
    if (e && e.st === "err") return notInPreview(e) ? blankCell(x) : unknownCell(x, errText(e));
    let R = e && e.st === "ok" ? e.res : null;
    const h = R ? null : headOf(flow);
    // A head's refusal is never `?`: the whole answer decides.
    if (!R && h && h.st === "ok" && idx >= 0 && idx < h.res.n) R = h.res;
    if (!R) return e || h ? blankCell(x, " bk-wait") : blankCell(x);
    if (!(idx >= 0 && idx < R.n)) return unknownCell(x, "Bank column: this row is not in the answer");
    if (!Array.isArray(R.be)) return blankCell(x);                 // no bank data: the key says why
    const ev = R.bfe[idx], ov = R.bfo[idx];
    const P = pipe(), words = P ? P.bankTip(R, idx) : "";
    // A fixed row the model cannot settle: `?` with its reason.
    if (ev < 0 && ov < 0) return P && P.bankUnknown(R, idx) ? unknownCell(x, words) : blankCell(x);
    const tier = P && P.bankDoubt && P.bankDoubt(R, idx) ? "" : ' data-tip="row"';
    return `<span class="${cellCls(x)}${clsOf(R, R.bcl[idx]).replace(" bkc-", " bkr-")}" title="${esc(words)}"${tier} ` +
      `data-bpv="${R.bpv[idx]}"><span class="bk-e${clsOf(R, R.bce[idx])}">${ev >= 0 ? ev : "·"}</span>` +
      `<span class="bk-sp">+</span><span class="bk-o${clsOf(R, R.bco[idx])}">${ov >= 0 ? ov : "·"}</span></span>`;
  }

  // ------------------------------------------------ the header + its key
  // The header's key, in plain words: the two counts, then the colours by what they mean. A cell's own hover says why
  // it has its colour, in the model's terms.
  const PART_E = { sel: ".bk-e", sample: "2", cls: "", name: "even", text: "reads from the even bank" };
  const PART_O = { sel: ".bk-o", sample: "1", cls: "", name: "odd", text: "reads from the odd bank" };
  // the reply's classes (bank_classes) by family: a family is listed when the arch's model has one of its classes
  const FAMILIES = [
    { of: (id) => id === "none", cls: "bkc-none", sample: "1", name: "grey", text: "one read or none a cycle: no wait" },
    { of: (id) => id.startsWith("green"), cls: "bkc-green_dark", name: "green",
      text: "the reuse cache or an earlier read keeps the bank free" },
    { of: (id) => id === "yellow", cls: "bkc-yellow", name: "yellow", text: "two reads in one bank may hold it up" },
    { of: (id) => id === "red" || id === "very_red", cls: "bkc-red", name: "red", text: "two reads in one bank hold it up" },
  ];
  function parts(e) {
    const R = e && e.st === "ok" ? e.res : null;
    const cl = R && Array.isArray(R.bank_classes) ? R.bank_classes : null;
    if (!cl) return [PART_E, PART_O];
    return [PART_E, PART_O].concat(FAMILIES.filter((f) => cl.some((c) => f.of(String(c.id))))
      .map((f) => ({ sel: null, sample: f.sample || "2", cls: f.cls, name: f.name, text: f.text })));
  }
  // true to the model's count (pipebank.py notes()["column"]): fixed-latency rows only, after the reuse cache, a
  // register named twice read once; a reuse hit is no read, on a row that yields too (reuse.yield_row_hits served)
  const KEY_HEAD = "Registers each instruction reads from the even and the odd bank: 2+1 is two from the even bank " +
    "and one from the odd. A bank reads one register a cycle. A register named twice counts once, and one the " +
    "reuse cache supplies does not count, on a row that yields too: its yield drops the cache only after its own " +
    "reads. Loads, stores and other variable-latency instructions show none.";
  function keyTitle(e) {
    if (!e) return KEY_HEAD;
    if (e.st === "wait") return /* not a wait: a tooltip, native option or abbreviated value. */ "register-bank reads: asking the serve…";
    if (e.st === "err") return notInPreview(e) ? "register-bank reads: " + KPreview.QUIET
      : "register-bank reads: unknown — " + ((e.err && e.err.error) || "no answer");
    if (e.kt) return e.kt;
    const R = e.res;
    // the serve's reason without its list of the laws on hand (sasspipe_model.js lawsCut)
    const absent = window.SassPipeModel && SassPipeModel.lawsCut ? SassPipeModel.lawsCut(R.bank_absent) : null;
    if (!Array.isArray(R.be)) return (e.kt = `no bank column for ${R.arch}: ` + (absent || "no bank data"));
    return (e.kt = KEY_HEAD);
  }

  SassCols.register({
    id: ID, label: "banks", order: 40, defaultOn: true, expanded: false,
    title: "Registers each instruction reads from the even and the odd bank (2+1: two from the even bank, one from the odd)",
    note: "register reads per bank, even+odd",
    hint: "Registers each instruction reads from the even and the odd bank",
    sel: ".sc-bank",
    parts: [PART_E, PART_O],
    keyTitle: KEY_HEAD,
    available(flow, opts) {
      if (!flow || !Array.isArray(flow.rw)) return false;
      if (!caps() || !lawFor(arch())) return false;
      // Only a shown column runs the model.
      if (opts && Array.isArray(opts.insns)) {
        ROWS.set(flow, opts.insns);
        if (SassCols.isOn(ID)) ask(flow);
      }
      return !noCatalogColumn(flow);
    },
    why(flow) {
      if (!flow || !Array.isArray(flow.rw)) return "this listing has no register read marks";
      const c = caps();
      if (!c) return "waiting for the serve's status";
      if (c.available === false) return c.why || "no pipeline model on this serve";
      const a = arch();
      if (lawFor(a) && noCatalogColumn(flow))
        return `no bank column: ${entryOf(flow, false).res.arch} has no pipe catalog`;   // short: a menu note must fit on one line
      return `no bank data for ${a || "this arch"}`;
    },
    // the label: its key follows the answer on screen
    header(ctx) {
      const e = shown(onScreen());
      ctx.col.parts = parts(e);
      ctx.col.keyTitle = keyTitle(e);
      // The form in the label itself: it reads with the key and tips off.
      return "banks";
    },
    cell,
    refCell: (ctx) => blankCell(!!ctx.expanded, " sc-blank"),
    blank: () => blankCell(SassCols.isExpanded(ID), " sc-blank"),
  });

  caps();          // ask early: the first listing plans with the answer in hand

  // The SASS pane draws a listing once its bank cells are known (app_sass.js renderSass): null when the column is off,
  // does not apply to the arch, or has the listing's answer (the whole one, or a head that covers the rows on screen;
  // a refusal draws `?`, or blank cells for the preview's own); else a promise that settles at the next answer or
  // status. Asking here is the column's own ask.
  function pending(flow, insns, scrolled) {
    if (!flow || !Array.isArray(flow.rw) || !Array.isArray(insns) || !SassCols.isOn(ID) ||
        SassCols.narrowHidden(ID)) return null;
    if (caps() === null) {
      const probe = window.Panes && Panes.probeStatus ? Panes.probeStatus() : null;
      return Promise.resolve(probe).then(() => {}, () => {});
    }
    const col = SassCols.get(ID);
    if (!lawFor(arch()) || (col && !col.available(flow, {}))) return null;     // the column draws no cells here
    ROWS.set(flow, insns);
    WANTED = flow;
    ask(flow);
    const e = entryOf(flow, false), h = headOf(flow);
    if ((e && (e.st === "ok" || e.st === "err")) ||
        (h && h.st === "ok" && (!scrolled || h.res.n >= flow.rw.length))) return null;
    if (!e && !h) return null;                 // nothing could be asked (no pipeline view): the cells say so
    return new Promise((res) => document.addEventListener("kscope:sass-pipe", () => res(), { once: true }));
  }

  // What the next build's reply should carry for the column (app_sass.js sassColumnsAsk): the extras of the request
  // ask() would send for a listing of the window's head, or null when the column draws nothing. The serve asks the
  // whole answer for a listing the head would cover whole, as ask() does.
  function askNext() {
    const P = pipe();
    if (!P || !SassCols.isOn(ID) || SassCols.narrowHidden(ID) || !CAPS || !lawFor(arch())) return null;
    const out = { head: windowHead(), mem_cycles: P.memWanted() };
    if (P.hidesWanted()) out.bank_stall_hides = true;
    return out;
  }
  // A build's reply brought the listing's answer (app_sass.js takeSassSeed): the head ask() would ask, or the whole.
  function seed(flow, insns, r) {
    const P = pipe();
    if (!P || !P.seed || !flow || !Array.isArray(flow.rw) || !r) return false;
    const k = headRows(flow);
    return r.head === true ? r.n === k && flow.rw.length > k && P.seed(flow, insns, r, k)
      : flow.rw.length <= k && P.seed(flow, insns, r);
  }

  window.SassBank = {
    askNext,
    seed,
    // tests + console: the answer for a listing (the pipeline view's entry), or null
    entry: (flow) => entryOf(flow, false),
    patch: () => patchCells(),     // tests + console: redraw the column's cells in place
    pending,
  };
})();
