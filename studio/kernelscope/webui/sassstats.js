"use strict";
// window.SassStats: instructions per pipe (docs/SASS_COLUMNS.md "Pipe stats"). The function's breakdown is a panel
// under the column header, closed by default (sass.pipeStats; the header's `pipe stats` button opens and closes it,
// and so does the panel's ✕); a block header of more than 8 instructions shows that block's mix on a slow hover. A row's pipe is the pipe
// column's: its pipe catalog entry (Panes.pipeOfRow), the name the SM Pipeline view shows too. By default the counts
// are per physical pipe (sass.pipeStatsPhysical). A row the catalog has not answered is pending and a form it has
// nothing for is "no pipe data", never a guess.
(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const SETTING = "sass.pipeStats";
  const PHYS = "sass.pipeStatsPhysical";
  const BLOCK_MIN = 9;                 // the owner: only blocks of more than eight instructions
  const OPS_SHOWN = 4;
  const KS = () => window.KSettings || null;
  const has = (id) => { const k = KS(); return !!(k && k.spec && k.spec(id)); };
  const isOpen = () => has(SETTING) && !!KS().get(SETTING);
  const setOpen = (v) => { if (has(SETTING)) KS().set(SETTING, !!v); paint(); };
  const physOn = () => has(PHYS) && !!KS().get(PHYS);
  // the opcode without its modifiers: a short list; the hover has the full forms
  const FORMS = new WeakMap();         // a row's opcode, worked out once per row object
  const formOf = (ins) => {
    let f = FORMS.get(ins);
    if (f === undefined) {
      f = String(ins.sass || "").replace(/^\s*@!?U?P\w+\s+/, "").trim().split(/\s+/)[0].replace(/;$/, "");
      FORMS.set(ins, f);
    }
    return f;
  };

  // ---------------------------------------------------- physical pipes
  // Flexible instructions contribute half to each physical pipe. A dual instruction occupies both
  // pipes, so it contributes one to each. The pipe column retains its logical instruction classes.
  const UNIT_NAMES = { alu: "ALU", fma: "FMA lite", fmaheavy: "FMA heavy", uniform: "Uniform", xu: "XU", fp64: "FP64",
                       tensor: "Tensor", tma: "TMA", lsu: "LSU", adu: "ADU", cbu: "CBU", tex: "TEX", misc: "Misc",
                       control: "Control", nopipe: "No pipe" };
  const FIXED = ["fmaheavy", "fma", "alu", "uniform"];
  const NO_PIPE = new Set(["control", "nopipe"]);
  const ONE_FMA = /^sm_(70|72|75|80)$/;
  // a law unit the table above lacks reads as the law's label without its note ("XU (MUFU)" -> "XU")
  const unitName = (u, labels) => UNIT_NAMES[u] ||
    String((labels && labels[u]) || u).replace(/\s*\(.*\)\s*$/, "");
  const unitsOf = (u) => (NO_PIPE.has(u) ? [] : [u]);
  const single = (u, labels) => ({ key: "unit:" + u, name: unitName(u, labels), pipe: u, label: u, kind: "one",
                                   units: unitsOf(u) });
  const FMA_DYN = { key: "dyn:fma", name: "FMA heavy or lite", pipe: "fma", label: "fma", kind: "dynamic",
                    units: ["fma", "fmaheavy"] };
  const ALU_DYN = { key: "dyn:alu", name: "ALU or FMA heavy", pipe: "alu", label: "alu-lite", kind: "dynamic",
                    units: ["alu", "fmaheavy"] };
  const FMA_BOTH = { key: "both:fma", name: "FMA heavy + lite", pipe: "fma", label: "fma-dual", kind: "both",
                     units: ["fma", "fmaheavy"] };
  const logical = (e) => {
    const name = (Panes.pipeLabel ? Panes.pipeLabel(e.label) : e.label) || e.pipe;
    return { key: "pipe:" + name, name, pipe: e.pipe, label: name, kind: "one" };
  };
  // The physical pipe of a pipe column name, in that pipe's colour.
  // A pipe list cached before the alu-lite rename may still say alu(lite).
  const ALU_LITE_LABELS = new Set(["alu-lite", "alu(lite)"]);
  function byName(e, arch) {
    if (ALU_LITE_LABELS.has(e.label)) return ALU_DYN;
    if (e.label === "fma(heavy+lite)") return FMA_BOTH;
    if (e.pipe === "fma" && e.label !== "fma(lite)" && e.label !== "fma(heavy)")
      return ONE_FMA.test(arch || "") ? Object.assign(logical(e), { key: "one:fma", name: "FMA", units: ["fma"] })
        : FMA_DYN;
    const u = e.label === "fma(heavy)" ? "fmaheavy" : e.label === "fma(lite)" ? "fma" : e.label === "tma" ? "tma" : e.pipe;
    return Object.assign(logical(e), { key: "unit:" + u, name: unitName(u), units: unitsOf(u) });
  }
  // Where one row counts: the law's units where a law rule places the form, else its pipe column name's pipe.
  function placeOf(e, arch, labels) {
    const u = e.units, own = byName(e, arch);
    if (!u || !u.law || !Array.isArray(u.units) || !u.units.length) return own;
    if (u.units.length === 1) return own.key === "unit:" + u.units[0] ? own : single(u.units[0], labels);
    const set = [...u.units].sort().join("|");
    if (u.mode === "both") return set === "fma|fmaheavy" ? FMA_BOTH :
      { key: "both:" + set, name: u.units.map((x) => unitName(x, labels)).join(" + "), pipe: u.units[0],
        label: u.units[0], kind: "both", units: u.units.slice() };
    if (set === "fma|fmaheavy") return FMA_DYN;
    if (set === "alu|fmaheavy") return ALU_DYN;
    return { key: "dyn:" + set, name: u.units.map((x) => unitName(x, labels)).join(" or "),
             pipe: u.units[0], label: u.units[0], kind: "dynamic", units: u.units.slice() };
  }

  // Counts over insns[a0..a1] (label rows skipped), per physical pipe or logical pipe class.
  // Flexible rows split their count; dual rows contribute one on both pipes.
  // The last count, while nothing it read has changed: the listing, the range, the physical choice, and the pipe
  // catalog (its generation, and the lookup itself). The panel repaints on status and settings events that change
  // none of them.
  let LAST = null;
  function mix(insns, a0, a1, physical) {
    const phys = physical === undefined ? physOn() : !!physical;
    const P = window.Panes || {}, gen = P.pipesGen ? P.pipesGen() : NaN, look = P.pipeOfRow;
    if (LAST && LAST.insns === insns && LAST.a0 === a0 && LAST.a1 === a1 && LAST.phys === phys &&
        LAST.gen === gen && LAST.look === look) return LAST.out;
    const out = count(insns, a0, a1, phys);
    LAST = { insns, a0, a1, phys, gen, look, out };
    return out;
  }
  const archOf = ins => Panes.pipeArch ? Panes.pipeArch(ins) : null;
  function count(insns, a0, a1, phys) {
    const by = new Map(), out = { n: 0, pending: 0, none: 0, pipes: [], physical: false };
    if (!Array.isArray(insns) || !window.Panes || !Panes.pipeOfRow) return out;
    out.physical = phys;
    const lo = Math.max(0, a0 == null ? 0 : a0), hi = Math.min(insns.length - 1, a1 == null ? insns.length - 1 : a1);
    const labelsOf = new Map();
    for (let a = lo; a <= hi; a++) {
      const ins = insns[a];
      if (!ins || ins.label != null || !ins.sass) continue;
      out.n++;
      const e = Panes.pipeOfRow(ins);
      if (e === undefined) { out.pending++; continue; }
      if (e === null || e.pipe === "nodata" || e.code) { out.none++; continue; }
      const col = logical(e), f = formOf(ins), op = f.split(".")[0];
      let t = col;
      if (out.physical) {
        const arch = archOf(ins);
        if (!labelsOf.has(arch)) labelsOf.set(arch, Panes.unitLabels ? Panes.unitLabels(arch) : null);
        t = placeOf(e, arch, labelsOf.get(arch));
      }
      const targets = out.physical && t.units.length > 1 ? t.units.map(u => single(u, labelsOf.get(archOf(ins)))) : [t];
      const half = out.physical && t.kind === "dynamic", weight = half ? 1 / targets.length : 1;
      for (const target of targets) {
        let b = by.get(target.key);
        if (!b) by.set(target.key, b = { name: target.name, pipe: target.pipe, label: target.label,
          kind: target.kind, units: target.units || [], n: 0, names: new Map(), ops: new Map(), forms: new Map(),
          always: { ops: new Map(), forms: new Map() }, half: { ops: new Map(), forms: new Map() } });
        b.n += weight;
        b.names.set(col.name, (b.names.get(col.name) || 0) + weight);
        b.ops.set(op, (b.ops.get(op) || 0) + weight);
        b.forms.set(f, (b.forms.get(f) || 0) + weight);
        const section = half ? b.half : b.always;
        if (t.kind === "both") section.dual = true;
        section.ops.set(op, (section.ops.get(op) || 0) + weight);
        section.forms.set(f, (section.forms.get(f) || 0) + weight);
      }
    }
    const rank = p => { const i = FIXED.indexOf(p.units[0]); return i < 0 ? FIXED.length : i; };
    out.pipes = [...by.values()].sort((p, q) => (phys ? rank(p) - rank(q) : 0) ||
      q.n - p.n || (p.name < q.name ? -1 : 1));
    out.units = new Set(out.pipes.flatMap((p) => p.units)).size;
    return out;
  }

  const pct = (k, n) => (n ? 100 * k / n : 0);
  const pctText = (k, n) => { const p = pct(k, n); return p > 0 && p < 1 ? "<1%" : Math.round(p) + "%"; };
  const sorted = (m) => [...m.entries()].sort((x, y) => y[1] - x[1] || (x[0] < y[0] ? -1 : 1));
  // a swatch and a bar segment take their pipe's colour, as the column's names do in pipe colours (style.css .pst-c)
  const colour = (p) => `class="pst-c" data-pipeline="${esc(p.pipe)}" data-label="${esc(p.label)}"`;
  const pending = (m) => [m.pending ? `${m.pending} pending` : "", m.none ? `${m.none} no pipe data` : ""]
    .filter(Boolean).join(" · ");
  // What a physical pipe's count holds, in a few words (its row's hover), or "" when the row says it all.
  function why(p) {
    const L = [];
    if (p.half && p.half.ops.size) L.push("Flexible instructions count half on each pipe");
    if (p.always && p.always.dual) L.push("Dual instructions count on both pipes");
    if (p.names.size > 1) L.push("Pipe column: " + sorted(p.names).map(([k, n]) => `${k} ${n}`).join(" · "));
    return L.join("\n");
  }

  // One stacked bar: a segment per pipe in the listed order; pending and no-data rows are a hatched tail.
  function barHtml(m) {
    const segs = m.pipes.map((p) => `<i ${colour(p)} style="flex-grow:${p.n}" ` +
      `title="${esc(p.name)}: ${p.n} (${pctText(p.n, m.n)})"></i>`).join("");
    const rest = m.pending + m.none;
    return `<div class="pst-bar" aria-hidden="true">${segs}` +
      (rest ? `<i class="pst-rest" style="flex-grow:${rest}" title="${esc(pending(m))}"></i>` : "") + `</div>`;
  }

  function opListHtml(p) {
    const ops = sorted(p.ops), shown = ops.slice(0, OPS_SHOWN);
    const all = sorted(p.forms).map(([f, k]) => `${f} ${k}`).join("\n");
    return `<span class="pst-ops" title="${esc(all)}">` +
      shown.map(([o, k]) => `${esc(o)} <b>${k}</b>`).join(" · ") +
      (ops.length > OPS_SHOWN ? ` · +${ops.length - OPS_SHOWN}` : "") + `</span>`;
  }

  // A physical pipe's opcodes, named by section only where the pipe counts flexible instructions half: the names tell
  // its own instructions from those, and a pipe with no flexible ones lists its opcodes bare. (A pipe with only
  // flexible ones keeps its "half this pipe".)
  function opsHtml(p, physical) {
    if (!physical) return opListHtml(p);
    if (!p.half.ops.size) return opListHtml(p.always);
    return `<span class="pst-sections">` + [["always this pipe", p.always], ["half this pipe", p.half]]
      .filter(([, section]) => section.ops.size)
      .map(([label, section]) => `<span class="pst-section"><span class="pst-section-name"` +
        (section.dual ? ` title="Dual instructions count on both pipes"` : "") + `>${label}</span> ` +
        opListHtml(section) + `</span>`).join("") + `</span>`;
  }

  // The head's right end: the physical switch and the ✕ that closes the panel (where "pipe catalog" was).
  function toolsHtml(m) {
    return `<label class="pst-phys" title="Count per physical pipe, or per pipe column name" data-tip="help">` +
      `<input type="checkbox"${physOn() ? " checked" : ""}> physical pipes</label>` +
      `<button type="button" class="pst-x" title="Close pipe stats" aria-label="Close pipe stats">` +
      (window.KIcons ? KIcons.svg("close", { size: 11 }) : "×") + `</button>`;
  }

  // The function's panel: the bar, then a row per pipe (count, share, a bar against the biggest, its opcodes).
  function panelHtml(m, blocks) {
    if (!m.n) return `<div class="pst-head"><span class="pst-sum">No instructions</span>${toolsHtml(m)}</div>`;
    const top = Math.max(0, ...m.pipes.map(p => p.n));
    let lastGroup = null;
    const rows = m.pipes.map((p) => {
      const tip = m.physical ? why(p) : "";
      const group = FIXED.includes(p.units[0]) ? "Fixed latency" : "Other pipes";
      const heading = m.physical && group !== lastGroup
        ? `<div class="pst-group">${group}</div>` : "";
      lastGroup = group;
      return heading + `<div class="pst-row" data-pipe="${esc(p.name)}"><i ${colour(p)}></i>` +
        `<span class="pst-name"${tip ? ` title="${esc(tip)}"` : ""}>${esc(p.name)}</span>` +
        `<span class="pst-n">${p.n}</span><span class="pst-pc">${pctText(p.n, m.n)}</span>` +
        `<span class="pst-mini"><i ${colour(p)} style="width:${pct(p.n, top).toFixed(1)}%"></i></span>` +
        opsHtml(p, m.physical) + `</div>`;
    }).join("");
    const more = pending(m);
    const k = m.physical ? m.units : m.pipes.length, unit = m.physical ? "physical pipe" : "pipe";
    return `<div class="pst-head"><span class="pst-sum"><b>${m.n}</b> instructions` +
      (blocks ? ` · ${blocks} block${blocks === 1 ? "" : "s"}` : "") +
      (k ? ` · ${k} ${unit}${k === 1 ? "" : "s"}` : "") + `</span>` +
      toolsHtml(m) + `</div>` + barHtml(m) +
      (rows ? `<div class="pst-grid">${rows}</div>` : "") +
      (more ? `<div class="pst-foot">${esc(more)}</div>` : "");
  }

  // ------------------------------------------------------------ the panel
  // Open by default, so it must never move the listing on its own (tests/test_cls_ui.py): it shows whenever the serve
  // answers pipes (its /api/status, known before a listing paints), paints in the same task as a new listing, and
  // keeps one height (sassstats.css) while its rows fill in, so neither an answer nor a new kernel moves the rows.
  let BTN = null, PANEL = null, FRAME = 0, WAITING = null;
  const served = () => {
    const st = window.Panes && Panes.statusSync ? Panes.statusSync() : null;
    return !!(st && st.sass_pipe && st.sass_pipe.pipes);
  };
  // The panel sits above the listing and scrolls away with it, so a press far down the listing brings it into view, and
  // closing it puts the rows back while the reader has not scrolled since.
  let BACK = null;
  function press() {
    const pane = document.getElementById("sassPane");
    const opening = !isOpen(), from = pane ? pane.scrollTop : 0;
    setOpen(opening);
    if (!pane) return;
    if (opening && from > 0) {
      PANEL.scrollIntoView({ block: "nearest" });
      BACK = { from, at: pane.scrollTop };
    } else {
      if (!opening && BACK && BACK.at === from) pane.scrollTop = BACK.from;
      BACK = null;
    }
  }
  function mount() {
    const slot = window.SassCols && SassCols.tools ? SassCols.tools() : null;
    if (!slot) return false;
    if (!BTN) {
      BTN = document.createElement("button");
      BTN.type = "button";
      BTN.className = "sc-tool sc-pstats";
      BTN.title = "Instructions per pipe in this function";
      BTN.setAttribute("aria-controls", "sassStats");
      // the words go when the line is short of room (sasscols.js .sc-tight): the icon stays
      BTN.setAttribute("aria-label", "pipe stats");
      BTN.innerHTML = (window.KIcons ? KIcons.svg("stats", { size: 11, cls: "sc-ticon" }) : "") +
        `<span class="sc-tl">pipe stats` + (window.KIcons ? KIcons.svg("chevron", { size: 10 }) : " ▾") + `</span>`;
      BTN.addEventListener("click", press);
      slot.insertBefore(BTN, slot.firstChild);
    }
    const head = document.getElementById("sassColHead");
    if (!PANEL && head) {
      PANEL = document.createElement("div");
      PANEL.id = "sassStats";
      PANEL.className = "pst";
      PANEL.setAttribute("role", "region");
      PANEL.setAttribute("aria-label", "Instructions per pipe");
      PANEL.hidden = true;
      // the head's tools are repainted with the panel: one listener each, on the panel
      PANEL.addEventListener("click", (e) => {
        if (!(e.target instanceof Element) || !e.target.closest(".pst-x")) return;
        const kb = document.activeElement && document.activeElement.closest && document.activeElement.closest(".pst-x");
        press();
        // the ✕ goes with the panel: the focus rests on the header row, never on 'pipe stats', whose next Enter
        // would open the panel again (the focus rule)
        if (kb) KFocus.rest(head);
      });
      PANEL.addEventListener("change", (e) => {
        if (e.target instanceof Element && e.target.matches(".pst-phys input") && has(PHYS)) KS().set(PHYS, !!e.target.checked);
      });
      head.after(PANEL);
    }
    return !!PANEL;
  }
  function paint() {
    FRAME = 0;
    if (!mount()) return;
    const open = isOpen();
    BTN.hidden = !served();
    BTN.setAttribute("aria-expanded", String(open));
    BTN.classList.toggle("sc-on", open);
    const cur = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    PANEL.hidden = !open || !cur || !served();
    if (PANEL.hidden) { PANEL.innerHTML = ""; WAITING = null; return; }
    // the blocks on screen (SassFlow.buildIndexMaps groups): the dead tail sasstail.js hides is no block of the listing
    const blocks = cur.M && Array.isArray(cur.M.groups)
      ? cur.M.groups.reduce((n, g) => n + (Array.isArray(g.ids) ? g.ids.length : 1), 0)
      : cur.flow && Array.isArray(cur.flow.blocks) ? cur.flow.blocks.length : 0;
    const m = mix(cur.insns);
    if (!m.pending) WAITING = null;
    else if (!WAITING || WAITING.rows !== cur.insns) WAITING = { rows: cur.insns, start: performance.now() };
    PANEL.innerHTML = m.pending ? `<div class="pst-head"><span class="pst-sum">${KElapsed.wait("Loading pipe stats…", WAITING.start)}</span>${toolsHtml(m)}</div>`
      : panelHtml(m, blocks);
    fitHeight();
  }
  // About a third of the pane, less the footer while the SM pipeline view docks in it (only a reader opens that), at
  // most 262 px. Nothing that changes while a kernel loads (its strip, its footer line) enters it, so the listing never
  // moves; it is set before the frame paints, and again when the pane or its footer resizes.
  const MAX_H = 262, SHARE = 0.3;
  // The pane's and footer's heights as the observer last saw them: read live after a paint, they forced a layout of
  // the listing just drawn, on every function switch. Live until the observer has run.
  let FIT_OBS = null, PANE_H = null, FOOT_H = null;
  function fitHeight() {
    const pane = document.getElementById("sassPane"), foot = document.getElementById("sassFoot");
    if (!PANEL || PANEL.hidden || !pane) return;
    const docked = foot && foot.querySelector("#sassPipe:not([hidden])");
    const dock = docked ? (FOOT_H != null ? FOOT_H : foot.offsetHeight) : 0;
    const paneH = PANE_H != null ? PANE_H : pane.clientHeight;
    const h = Math.round(Math.min(MAX_H, Math.max(56, (paneH - dock) * SHARE)));
    if (PANEL.style.height !== h + "px") PANEL.style.height = h + "px";
    if (!FIT_OBS && typeof ResizeObserver === "function") {
      FIT_OBS = new ResizeObserver((entries) => {
        // laid out already: no forced layout
        // the entries' own sizes (the pane has no padding), never a read of a layout another callback dirtied
        for (const e of entries) {
          if (e.target === pane) PANE_H = Math.round(e.contentRect.height);
          else if (e.target === foot) {
            const b = e.borderBoxSize && e.borderBoxSize[0];
            FOOT_H = b ? Math.round(b.blockSize) : foot.offsetHeight;
          }
        }
        fitHeight();
      });
      FIT_OBS.observe(pane);
      if (foot) FIT_OBS.observe(foot);
    }
  }
  function schedule() {
    if (FRAME || typeof requestAnimationFrame !== "function") return;
    FRAME = requestAnimationFrame(paint);
  }
  // a new listing: the panel recounts in the same task, so it never paints a frame late, and a card of the old
  // one's header goes
  let PAINTED = null;
  if (window.SassCols && SassCols.onPlan) SassCols.onPlan(() => {
    leave();
    const cur = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    if (cur !== PAINTED) { PAINTED = cur; BACK = null; paint(); } else schedule();
  });
  // the status landed (its first answer sends no event) or changed: whether the serve answers pipes
  if (window.Panes && Panes.probeStatus) Panes.probeStatus().then(() => schedule(), () => {});
  document.addEventListener("kscope:status", () => schedule());
  // the pipe catalog answered more rows (panes_sass.js fillPipes)
  document.addEventListener("kscope:pipes", () => {
    if (isOpen()) schedule();
    if (CARD && !CARD.hidden && SHOWN) showCard(SHOWN);
  });
  if (KS() && KS().on) {
    KS().on(SETTING, () => schedule());
    if (has(PHYS)) KS().on(PHYS, () => { schedule(); if (CARD && !CARD.hidden && SHOWN) showCard(SHOWN); });
  }

  // ------------------------------------------------- the block hover card
  // Slow hover only, so a quick pass shows nothing. It runs on the tip layer's clock and speed gate like every hover
  // card (tooltips.js KTooltips.latch, ui.tipIntent; docs/SETTINGS.md "Hover timing"), so it is off with the tooltips
  // master switch too. A touch is a click, not a hover. Without the tip layer: a DWELL_MS rest.
  const DWELL_MS = 320;
  let CARD = null, SHOWN = null, OVER = null, BIG = false, AT_X = null, LATCH = null, TICK = 0;
  const tipsOn = () => !(window.KTooltips && KTooltips.enabled && !KTooltips.enabled());
  // A header's card on the latch (null closes it); the latch is made at first use, after the tip layer loaded.
  function aim(head) {
    // in "fade" the card fades as a title's tip does
    if (!LATCH && window.KTooltips && KTooltips.latch) {
      LATCH = KTooltips.latch((h) => (h ? showCard(h) : hideCard()), 0, { card: () => CARD });
    }
    if (LATCH) { LATCH.set(head); return; }
    clearTimeout(TICK);
    TICK = head ? setTimeout(() => { TICK = 0; if (OVER === head) showCard(head); }, DWELL_MS) : 0;
    if (!head) hideCard();
  }
  function blockMix(head) {
    const card = head.closest(".sbcard[data-a0]");
    const cur = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    if (!card || !cur) return null;
    return { card, m: mix(cur.insns, +card.dataset.a0, +card.dataset.a1) };
  }
  function cardHtml(name, m, region) {
    const legend = m.pipes.map((p) => `<span class="sbpc-k"><i ${colour(p)}></i>${esc(p.name)} <b>${p.n}</b></span>`).join("");
    const more = pending(m);
    return `<div class="sbpc-head"><b>${esc(name)}</b> · ${m.n} inst</div>` +
      // a merged run's words (sassblocks.js data-region): the card says them, so the head carries no tip of its own
      (region ? `<div class="sbpc-sub">${esc(region)}</div>` : "") + barHtml(m) +
      `<div class="sbpc-legend">${legend}</div>` + (more ? `<div class="pst-foot">${esc(more)}</div>` : "");
  }
  function showCard(head) {
    const got = tipsOn() && head.isConnected ? blockMix(head) : null;
    if (!got || got.m.n < BLOCK_MIN || (!got.m.pipes.length && !got.m.pending)) { hideCard(); return; }
    // rows nothing asked for (the pipe column off, the stats panel shut): the card asks as it opens, and the answer
    // draws it again (kscope:pipes); that redraw asks nothing more
    if (SHOWN !== head && got.m.pending && window.PanesSass && PanesSass.askShownPipes) PanesSass.askShownPipes();
    if (!CARD) {
      CARD = document.createElement("div");
      CARD.id = "sbPipeCard";
      CARD.className = "sbpc";
      CARD.setAttribute("role", "tooltip");
      CARD.hidden = true;
      document.body.appendChild(CARD);
    }
    const id = head.querySelector(".sb-id");
    CARD.innerHTML = cardHtml(id ? id.textContent : "block", got.m, head.dataset.region || "");
    CARD.hidden = false;
    // warm, the latch moves the card from header to header without closing it between them
    if (SHOWN && SHOWN !== head) SHOWN.removeAttribute("aria-describedby");
    SHOWN = head;
    head.setAttribute("aria-describedby", CARD.id);
    // under the header (else above it), at the pointer, inside the window (tooltips.js "inside the window")
    const r = head.getBoundingClientRect(), x = AT_X != null ? AT_X : r.left + 40;
    if (window.KTooltips && KTooltips.fit) { KTooltips.fit(CARD, r, { left: x - 24, gap: 4 }); return; }
    CARD.style.left = (x - 24) + "px"; CARD.style.top = (r.bottom + 4) + "px";
  }
  function leave() {
    OVER = null; BIG = false;
    if (LATCH) LATCH.now(); else { clearTimeout(TICK); TICK = 0; }
    hideCard();
  }
  function hideCard() {
    if (SHOWN) SHOWN.removeAttribute("aria-describedby");
    SHOWN = null;
    if (CARD && !CARD.hidden) CARD.hidden = true;
  }
  // a header with a card to show: a small block is no hover target, so it warms no tip
  function bigBlock(head) {
    const got = blockMix(head);
    return !!got && got.m.n >= BLOCK_MIN && (got.m.pipes.length > 0 || got.m.pending > 0);
  }
  // pointermove, not mouseover: the hover gate (hoverintent.js) holds back cold mouseovers inside the listing
  document.addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;
    const h = e.target instanceof Element ? e.target.closest("#sass .sbcard > .sbhead") : null;
    // a part of the header with its own tip (an edge chip, ↺ loop) shows that tip alone, not the card under it too
    const own = h && e.target.closest("[title], [data-kstip]");
    const t = own && own !== h && h.contains(own) ? null : h;
    if (t !== OVER) {
      OVER = t; BIG = !!t && bigBlock(t);
      if (!BIG) aim(null);
    }
    if (!t) return;
    AT_X = e.clientX;
    // every move: the latch keeps a pending card's clock, re-arms one the switch or a scroll closed, and keeps one a
    // "?" mode touch holds open (the pointer left the header for the "?" and came back: its last ask must be this one)
    if (BIG) aim(t);
  }, { capture: true, passive: true });
  // A merged region's words (sassblocks.js data-region) are the header's tip only where no card will say them and the
  // pointer is on no part with a tip of its own (an edge chip, ↺ loop): one popup, never two and never none. Set on
  // pointerover, which comes before the mouseover the tip layer reads the title on.
  document.addEventListener("pointerover", (e) => {
    if (e.pointerType === "touch") return;
    const h = e.target instanceof Element ? e.target.closest("#sass .sbcard > .sbhead[data-region]") : null;
    if (!h) return;
    const own = e.target.closest("[title], [data-kstip]");
    if (!(own && own !== h && h.contains(own)) && !bigBlock(h)) {
      if (!h.hasAttribute("title") && !h.hasAttribute("data-kstip")) h.title = h.dataset.region;
    } else {
      h.removeAttribute("title");
      h.removeAttribute("data-kstip");
    }
  }, { capture: true, passive: true });
  // a pending card goes too: a scroll moves the header from under the pointer
  document.addEventListener("mouseout", (e) => { if (!e.relatedTarget) leave(); }, true);
  // a press on the card itself (it takes the pointer in "fade" only) pins it there (tooltips.js latch), so it stays
  document.addEventListener("pointerdown", (e) => { if (!(CARD && CARD.contains(e.target))) leave(); }, true);
  document.addEventListener("scroll", () => { if (SHOWN || OVER) leave(); }, true);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && (SHOWN || OVER)) leave(); }, true);

  window.SassStats = { mix, placeOf, why, refresh: schedule, isOpen, setOpen, physOn, showCard, hideCard, BLOCK_MIN };
})();
