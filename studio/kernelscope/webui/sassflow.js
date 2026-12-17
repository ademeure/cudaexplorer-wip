"use strict";
// SASS-pane flow layers (list view and exact def-use) over the per-function flow object (lineinfo-split/sassflow@1,
// docs/SASS_VIEWER.md §1.5). Artifacts without flow keep app.js's fallback rendering. window.SassFlow is at the end.

(function () {
  const esc = Panes.esc, hex = Panes.hex;

  // Persisted layer state; KSettings owns the values. dctrl is the control gutter inside diff-vs-ref mode (off by
  // default: docs/SASS_VIEWER.md §2.7). ktime is the measured wait gutter (docs/KTIME_PLAN.md D12): on by default,
  // and it draws nothing when flow.ktime_wait is absent.
  const LAYER_IDS = { view: "sass.view", ctrl: "sass.ctrlGutter", live: "sass.liveDisplay",
                      dctrl: "sass.diffCtrl",
                      chiproles: "sass.liveChipRoles",
                      ktime: "sass.ktimeGutter", memory: "sass.memoryFlight" };
  const state = { view: KSettings.get(LAYER_IDS.view), ctrl: KSettings.get(LAYER_IDS.ctrl),
                  live: KSettings.get(LAYER_IDS.live), dctrl: KSettings.get(LAYER_IDS.dctrl),
                  chiproles: KSettings.get(LAYER_IDS.chiproles),
                  ktime: KSettings.get(LAYER_IDS.ktime), memory: KSettings.get(LAYER_IDS.memory),
                  regview: KSettings.get("sass.regView"), regpos: KSettings.get("sass.regViewPos") };
  Object.keys(LAYER_IDS).forEach(k => KSettings.on(LAYER_IDS[k], (v) => {
    state[k] = v;
    paintCtl();
    if (rerender) rerender();
  }));
  const sassDeps = () => window.Panes ? Panes.depHighlightEnabled("sass") : false;

  // A row index instead of a query per row, and paint sets instead of a document sweep per clear. "reg" is shared with app.js.
  const sassRow = Panes.rowIndex("#sass", ".row[data-i]", "data-i");
  const regMarks = Panes.marks("reg"), sbxMarks = Panes.marks("sbx"),
        liveMarks = Panes.marks("live"), roleMarks = Panes.marks("regroles");

  let CUR = null;
  let BARE = null;       // what flow-less rows on screen are (clearCurrent), so the SM Latency Model can say why it is idle
  let rerender = null;   // app.js's renderSass, re-invoked on layer/view toggles

  function hasFlow(F) {
    const fl = F && F.flow;
    return !!(fl && typeof fl.schema === "string" &&
      fl.schema.indexOf("lineinfo-split/sassflow@") === 0 &&
      Array.isArray(fl.blocks) && Array.isArray(fl.regs));
  }

  const mapCache = new WeakMap();
  // A display group is one basic block, or a maximal run of them that a lone fall-through joins end to end.
  function displayGroups(blocks, edges) {
    const inDeg = new Map(), outs = new Map();
    (edges || []).forEach(([u, v, k]) => {
      inDeg.set(v, (inDeg.get(v) || 0) + 1);
      if (!outs.has(u)) outs.set(u, []);
      outs.get(u).push([v, k]);
    });
    const headOf = [];                      // block id -> the id its group starts at
    blocks.forEach((b, i) => {
      const o = outs.get(i - 1) || [];
      // Merge only a straight line: i-1's one successor is the plain fall-through to i, i has one predecessor and is no
      // loop header. Guarded branches, BSYNC/BREAK, CALL/WARPSYNC edges and branch targets keep their boundary.
      const straight = i > 0 && !b.loop_header && (inDeg.get(i) || 0) === 1 &&
        o.length === 1 && o[0][0] === i && o[0][1] === "ft";
      headOf[i] = straight ? headOf[i - 1] : i;
    });
    const byHead = new Map();               // head id -> {head, tail, first, last, ids}
    blocks.forEach((b, i) => {
      const g = byHead.get(headOf[i]);
      if (!g) byHead.set(headOf[i], { head: headOf[i], tail: i, first: b.first,
                                      last: b.last, ids: [i],
                                      loop_header: !!b.loop_header,
                                      label: b.label || null });
      else { g.tail = i; g.last = b.last; g.ids.push(i); }
    });
    return { groups: [...byHead.values()], headOf };
  }

  function buildIndexMaps(insns, flow) {
    let M = mapCache.get(flow);
    if (M && M.insns === insns) return M;
    const arrOf = [], idxOf = new Array(insns.length).fill(null);
    insns.forEach((ins, i) => {
      if (ins.label != null) return;
      idxOf[i] = arrOf.length;
      arrOf.push(i);
    });
    const regbit = {};
    flow.regs.forEach((r, b) => { regbit[r] = b; });

    const depsByUse = new Map(), depsByDef = new Map();
    (flow.raw_deps || []).forEach((d) => {
      const [u, df, rb] = d;
      if (!depsByUse.has(u)) depsByUse.set(u, []);
      depsByUse.get(u).push([df, rb]);
      if (!depsByDef.has(df)) depsByDef.set(df, []);
      depsByDef.get(df).push([u, rb]);
    });
    const sbByProd = new Map(), sbByCons = new Map();
    (flow.sb_deps || []).forEach(([p, c, bar]) => {
      if (!sbByProd.has(p)) sbByProd.set(p, []);
      sbByProd.get(p).push([c, bar]);
      if (!sbByCons.has(c)) sbByCons.set(c, []);
      sbByCons.get(c).push([p, bar]);
    });

    const blockOf = new Array(arrOf.length).fill(0);
    flow.blocks.forEach(b => { for (let i = b.first; i <= b.last && i < blockOf.length; i++) blockOf[i] = b.id; });

    // Display groups are a rendering rule; flow.blocks stays the textbook partition (sass_sched/cfg.py). A guarded
    // @P0 EXIT ends a block, but exiting threads leave the graph, so the next lone instruction would be drawn as its own
    // "block" (16 of 68 in dsv4_fp4_gemv_edown_t6). Every id stays visible: a merged head is chipped B0–B1.
    const all = displayGroups(flow.blocks, flow.edges || []);
    const headOf = all.headOf;

    // sasstail.js may have dropped the trailing trap and NOP pad, but the CFG still describes the whole function:
    // skip groups that live entirely in the dropped region and clamp one that reaches into it.
    const nVis = arrOf.length;
    const groups = all.groups.filter(g => g.first < nVis).map(g => {
      if (g.last < nVis) return g;
      const ids = g.ids.filter(id => flow.blocks[id] && flow.blocks[id].first < nVis);
      return Object.assign({}, g, { ids, last: nVis - 1,
                                    tail: ids.length ? ids[ids.length - 1] : g.head });
    });

    const blockStartArr = new Map();
    groups.forEach(g => {
      let a = arrOf[g.first];
      if (a == null) return;
      while (a > 0 && insns[a - 1].label != null) a--;
      blockStartArr.set(a, g);
    });

    const rwCache = new Map();
    function rwAt(idx) {
      let m = rwCache.get(idx);
      if (!m) {
        m = new Map();
        ((flow.rw || [])[idx] || []).forEach(([rb, mk]) => m.set(rb, mk));
        rwCache.set(idx, m);
      }
      return m;
    }
    const covers = (reg, i) => ((flow.live || {})[reg] || []).some(([s, e]) => s <= i && i <= e);
    // The pipeline drops live intervals for size on big functions: degrade honestly, never claim "nothing live".
    const liveDropped = !!(flow.validation && flow.validation.live_dropped_for_size) ||
      (flow.regs.length > 0 && Object.keys(flow.live || {}).length === 0 &&
       (flow.live_counts || []).some(c => c > 0));
    const isPred = (idx) => {
      const a = arrOf[idx];
      const s = a != null && insns[a] ? (insns[a].sass || "") : "";
      return s.charAt(0) === "@";
    };
    // live-after(i) (§1.5): covered at i+1 and the i+1 mark is not an unpredicated pure write. Every "still live" /
    // "dies here" surface goes through this one rule: a write at i+1 kills the old value even though an interval covers it.
    function liveAfterOne(reg, idx) {
      if (!covers(reg, idx + 1)) return false;
      const mkN = rwAt(idx + 1).get(regbit[reg]);
      return !(mkN === 0 && !isPred(idx + 1));   // reborn: the old value died
    }
    const diesAt = (reg, idx) => covers(reg, idx) && !liveAfterOne(reg, idx);

    function liveAfter(idx) {
      const rwHere = rwAt(idx), outp = [];
      for (const reg of flow.regs) {
        const mkH = rwHere.has(regbit[reg]) ? rwHere.get(regbit[reg]) : null;
        const born = mkH === 0 || mkH === 2;
        if (liveAfterOne(reg, idx)) outp.push({ reg, born, last: false });
        else if (covers(reg, idx)) outp.push({ reg, born, last: true }); // dies here
      }
      return outp;
    }
    M = { insns, arrOf, idxOf, regbit, depsByUse, depsByDef,
          sbByProd, sbByCons, blockOf, blockStartArr, groups, headOf,
          rwAt, liveAfter, covers, diesAt, liveDropped };
    mapCache.set(flow, M);
    return M;
  }

  // Control gutter: fixed sub-cells (↑2 ↓1 w013) of exact toolchain bits; the stall and yield have their own column.
  const CTRL_TITLE = "Control bits: ↑k/↓k set write/read scoreboard k · w2 waits on scoreboard 2, " +
    "w02 on 0 and 2, ¬2 on all but 2 " +
    "(the stall and the yield are the S/Y column)";
  const CTRL_PARTS = [
    { sel: ".cgw", sample: "↑2", cls: "cgw", name: "write barrier",
      text: "scoreboard 2 stays set until the result is written; click: its waits" },
    { sel: ".cgr", sample: "↓1", cls: "cgr", name: "read barrier",
      text: "scoreboard 1 stays set until the sources are read; click: its waits" },
    { sel: ".cgq", sample: "w03", cls: "cgq", name: "wait",
      // The key must stay no wider than the old line, or the window clamps it off its cells.
      text: "on scoreboards 0 and 3; ¬2: all but 2; click: its setters" },
  ];
  function ctrlCellHtml(c) {
    if (!c) return `<span class="cg cg-none" title="no encodings for this row (missing hex pair)">○</span>`;
    const [, , wb, rb, wait] = c;
    const waitBits = CtrlWait.bitsOfMask(wait);
    const waitTxt = CtrlWait.text(waitBits);
    const pad = (s, n) => s + " ".repeat(Math.max(0, n - s.length));
    // sbfocus.js makes a scoreboard sub-cell a click target.
    const sb = (k, t) => ` data-sb="${esc(k)}" data-sbt="${t}"`;
    const cell = (txt, n, cls, at) => `<span class="${cls}"${at || ""}>${esc(pad(txt, n))}</span>`;
    const wtitle = ` title="${CtrlWait.title(waitBits)}" data-tip="row"`;
    return `<span class="cg">` +
      cell(wb !== 7 ? "↑" + wb : "", 3, "cgw", wb !== 7 ? sb(wb, "wb") : "") +
      cell(rb !== 7 ? "↓" + rb : "", 3, "cgr", rb !== 7 ? sb(rb, "rb") : "") +
      cell(waitTxt, CtrlWait.CELL_CHARS, "cgq", waitBits.length ? sb(waitBits.join(""), "wait") + wtitle : "") +
      `</span>`;
  }
  // The stall column, just left of the SASS text: the count, then the yield bit (decoded active-low) as Y or blank.
  const STALL_TITLE = "Stall cycles before this warp's next instruction may issue, " +
    "then Y when the warp also yields (its own 1-character column)";
  const STALL_PARTS = [
    { sel: ".sc-num", sample: "13", cls: "cgs cg-slow", name: "stall",
      text: "13 cycles before this warp's next instruction may issue" },
    { sel: ".sc-y", sample: "Y", cls: "cgs cg-slow", name: "yield",     // the count's colour
      text: "the warp yields: another warp may issue next (blank: no yield)" },
  ];
  // `ref` is the reference row's word in diff-vs-ref mode: a differing stall or yield is marked here too.
  function stallCellHtml(c, ref) {
    if (!c) return `<span class="sc-stall sc-cell cg-none" title="no encodings for this row (missing hex pair)">○</span>`;
    const [stall, y] = c;
    const d = ref && (ref[0] !== stall || !!ref[1] !== !!y);
    return CtrlWait.stallCellHtml(stall, y, d ? {
      extra: "sd-stall-diff", title: CtrlWait.stallDiffTitle(stall, y, ref) } : null);
  }

  // flow.ktime_wait is idx-parallel to flow.ctrl: the median cycles a row's warps waited, from a ktime@1 capture.
  // null is "no wait point here", not "waited 0". Only setKtimeWaits writes it.
  // Two pure joins: tests/test_ktime_ui.py runs this block bare under node.
  // ==== SFPURE-BEGIN ========================================================

  // Label records occupy array slots, so this is not the ktime artifact's points[].row: cross-pane joins go through addresses.
  function rowIndexOfAddr(insns, addr) {
    if (!Array.isArray(insns)) return null;
    if (typeof addr !== "number" || !isFinite(addr)) return null;
    for (let i = 0; i < insns.length; i++)
      if (insns[i] && insns[i].label == null && insns[i].addr === addr)
        return i;
    return null;
  }

  // An address the shard's pc_map (KTIME_PLAN D11) does not know answers null, never itself: in a shard listing the
  // original number is another row's address.
  function mapAddr(map, addr) {
    if (typeof addr !== "number" || !isFinite(addr)) return null;
    if (!map) return addr;
    const v = map.get(addr);
    return (typeof v === "number" && isFinite(v)) ? v : null;
  }

  function remapAddrMap(byAddr, map) {
    if (!map || !byAddr) return byAddr;
    const out = new Map();
    byAddr.forEach((v, a) => {
      const b = mapAddr(map, a);
      if (b != null) out.set(b, v);
    });
    return out;
  }

  function addrMapOf(pcMap) {
    if (!pcMap || typeof pcMap !== "object") return null;
    const m = new Map();
    const num = (k) => (typeof k === "number" ? k : parseInt(String(k), 16));
    Object.keys(pcMap).forEach((k) => {
      const a = num(k), b = num(pcMap[k]);
      if (isFinite(a) && isFinite(b)) m.set(a, b);
    });
    return m.size ? m : null;
  }

  // null when no address matched: a gutter of empty cells over the wrong function is worse than no gutter.
  function ktimeWaitArray(insns, byAddr) {
    if (!Array.isArray(insns) || !byAddr || !byAddr.size) return null;
    const out = [];
    let hit = 0;
    for (let i = 0; i < insns.length; i++) {
      const ins = insns[i];
      if (!ins || ins.label != null) continue;
      const v = byAddr.get(ins.addr);
      if (ktCy(v) != null) { out.push(v); hit++; }
      else out.push(null);
    }
    return hit ? out : null;
  }

  function ktCy(v) {
    if (typeof v === "number") return isFinite(v) ? v : null;
    if (v && typeof v === "object" && typeof v.cy === "number"
        && isFinite(v.cy)) return v.cy;
    return null;
  }
  function ktCls(v) {
    return (v && typeof v === "object" && typeof v.cls === "string")
      ? v.cls : null;
  }
  // The same four tiers as Ktimeline.shareTier: under 1 %, 5 %, 20 %, and above.
  function ktShareTier(v) {
    const s = (v && typeof v === "object" && typeof v.share === "number"
               && isFinite(v.share)) ? v.share : null;
    if (s == null) return null;
    return s < 0.01 ? 0 : s < 0.05 ? 1 : s < 0.2 ? 2 : 3;
  }

  // The ktime pane's waiter and producer pcs as row indexes; a pc the listing lacks lights nothing.
  function ktimeFocusPlan(insns, focus, map) {
    const out = { waiter: null, producers: [], cls: null };
    if (!focus || !Array.isArray(insns)) return out;
    out.cls = typeof focus.cls === "string" ? focus.cls : null;
    const at = (pc) => {
      if (pc == null) return null;
      const a = typeof pc === "number" ? pc : parseInt(String(pc), 16);
      const b = mapAddr(map || null, a);
      return b != null ? rowIndexOfAddr(insns, b) : null;
    };
    if (focus.waiter) out.waiter = at(focus.waiter.pc);
    (focus.producers || []).forEach((q) => {
      const i = at(q && q.pc);
      if (i != null && i !== out.waiter && out.producers.indexOf(i) < 0)
        out.producers.push(i);
    });
    // A span (a SASS block, a bracket) lights every instruction row from first to last.
    const sp = focus.span;
    if (sp) {
      out.span = [];
      const a = at(sp.first), b = at(sp.last);
      if (a != null && b != null)
        for (let i = Math.min(a, b); i <= Math.max(a, b); i++)
          if (i !== out.waiter && !(insns[i] && insns[i].label != null)) out.span.push(i);
    }
    return out;
  }
  // ==== SFPURE-END ==========================================================

  const KT_STEPS = 5;
  function ktHeat(v, max) {
    if (!(v > 0) || !(max > 0)) return 0;
    const k = Math.ceil(KT_STEPS * (v / max)) - 1;
    return Math.max(0, Math.min(KT_STEPS - 1, k));
  }
  // Memoised per flow: a scan per painted row would make the gutter quadratic.
  const ktMaxCache = new WeakMap();
  function ktMaxOf(flow) {
    if (!flow || !Array.isArray(flow.ktime_wait)) return 0;
    if (ktMaxCache.has(flow)) return ktMaxCache.get(flow);
    let m = 0;
    for (const v of flow.ktime_wait) {
      const c = ktCy(v);
      if (c != null && c > m) m = c;
    }
    ktMaxCache.set(flow, m);
    return m;
  }
  // The wait cell's face (sass.waitsView, docs/SASS_COLUMNS.md): its number alone (the default, just the
  // median with nothing left or right of it), with the share that did not wait, or between min and max. The number
  // is the Warp timeline's "SASS cells" statistic (kt.stat, the median by default).
  const KT_VIEWS = ["one", "zero", "range"];
  function ktView() {
    const K = window.KSettings;
    const v = K && K.spec && K.spec("sass.waitsView") ? K.get("sass.waitsView") : null;
    return KT_VIEWS.indexOf(v) >= 0 ? v : "one";
  }
  function ktSetView(v) {
    const K = window.KSettings;
    if (K && K.spec && K.spec("sass.waitsView")) K.set("sass.waitsView", v);
  }
  // A ktime of kernel A must never paint kernel B's rows.
  let KTWAITS = null, KTFN = null;
  // Which map applies is decided at paint time (effectiveMap): a map kept past its listing put shifted waits on the
  // baseline, and a peek this map does not describe gets no join at all.
  let KTMAP = null, KTPID = null;
  let KTSCHED = null;                // the chip of a labelled run's waits (paintKtimeSchedule)
  const REFUSE = new Map();          // an empty map: every address -> null
  function effectiveMap() {
    const A = (typeof window !== "undefined") ? window.AppLive : null;
    const peek = (A && typeof A.patchPeek === "function") ? A.patchPeek() : null;
    const pid = (peek && peek.listing != null) ? peek.listing : null;
    if (pid == null) return null;                       // the baseline listing
    if (KTMAP && KTPID != null && String(KTPID) === String(pid)) return KTMAP;
    return REFUSE;                                      // a listing with no map
  }
  const curFn = () => {
    const f = (typeof document !== "undefined")
      ? document.getElementById("func") : null;
    return f ? f.value : null;
  };

  function applyKtimeWaits(flow, insns) {
    if (!flow) return;
    const fn = curFn();
    const mine = KTWAITS && (KTFN == null || fn == null || KTFN === fn)
      && (!window.OutputPane?.ktimeMatchesSass || OutputPane.ktimeMatchesSass(insns));
    const arr = mine ? ktimeWaitArray(insns, remapAddrMap(KTWAITS, effectiveMap()))
                     : null;
    if (arr) flow.ktime_wait = arr;
    else delete flow.ktime_wait;
    // Once any row has a spread every cell takes the wide form, or measured rows shift against the others.
    const range = !!(arr && arr.some((v) => ktRange(v) != null));
    if (range) flow.ktime_range = true;
    else delete flow.ktime_range;
    ktMaxCache.delete(flow);
    paintKtimeSchedule(arr ? KTSCHED : null);
  }
  // while the wait column shows the waits of a run measured on a changed kernel or an unverified build, its chip
  // (OutputPaneKtime.ktimeScheduleOf: {label, bad, words}) sits beside the pane's title, the whole label its title.
  function paintKtimeSchedule(sc) {
    const el = typeof document !== "undefined" ? document.getElementById("sassKtSched") : null;
    if (!el) return;
    el.innerHTML = sc ? `<span class="badge ${sc.bad ? "bad" : "warn"}" title="${esc(sc.label)}">`
      + `${esc(sc.words.toUpperCase())}</span>` : "";
  }

  // The one producer of flow.ktime_wait (docs/KTIME_PLAN.md D12); null clears it, since a stale count on a moved row is wrong.
  function setKtimeWaits(byPc, opts) {
    KTWAITS = null;
    KTFN = (opts && opts.fn) || null;
    KTMAP = addrMapOf(opts && opts.pcMap);
    KTPID = (opts && opts.patchId != null) ? opts.patchId : null;
    KTSCHED = (opts && opts.schedule) || null;
    if (byPc) {
      const m = new Map();
      const put = (k, v) => {
        const a = typeof k === "number" ? k : parseInt(String(k), 16);
        if (isFinite(a) && ktCy(v) != null) m.set(a, v);
      };
      if (typeof byPc.forEach === "function" && byPc instanceof Map)
        byPc.forEach((v, k) => put(k, v));
      else Object.keys(byPc).forEach((k) => put(k, byPc[k]));
      if (m.size) KTWAITS = m;
    }
    // opts.capture: a capture is held (a marks-only one sets no waits, yet its mark labels ride on this redraw)
    const hadCapture = KTCAPTURE;
    KTCAPTURE = !!(opts && opts.capture);
    if (CUR) {
      const hadWaits = !!(CUR.flow && CUR.flow.ktime_wait);
      applyKtimeWaits(CUR.flow, CUR.insns);
      // With no capture before or after, the rows hold nothing of ktime, so the redraw would draw them again
      // unchanged: it refilled every card of the listing twice per open and build of an uncaptured kernel.
      const quiet = !hadCapture && !KTCAPTURE && !hadWaits && !(CUR.flow && CUR.flow.ktime_wait);
      if (rerender && !quiet) rerender();
    }
  }
  let KTCAPTURE = false;

  // The cell shows what the row waited for (the worst producer's class, in the timeline's palette) and how much (a tint
  // scaled to this kernel's biggest wait).
  const KT_CLASSES = ["vmem", "tma", "mma", "smem", "sync", "alu", "other"];
  // Classes on rows already in the DOM, never a re-render: a hover crosses dozens of bands. A pin and a hover layer
  // live at once so a reader can compare them.
  const KT_FOCUS_CLASSES = ["kt-hl", "kt-hov", "kt-prod", "kt-prod-pin"];
  let KTFOCUS = { pin: null, hover: null };

  function ktRows() {
    if (typeof document === "undefined") return [];
    return [...document.querySelectorAll("#sass .row[data-i]")];
  }

  function paintKtimeFocus() {
    if (typeof document === "undefined") return;
    const rows = ktRows();
    if (!rows.length) return;
    const byI = new Map();
    rows.forEach((r) => {
      KT_FOCUS_CLASSES.forEach((c) => r.classList.remove(c));
      r.style.removeProperty("--ktf");
      const i = +r.dataset.i;
      if (isFinite(i)) byI.set(i, r);
    });
    const lay = (plan, waiterCls, prodCls) => {
      if (!plan) return;
      const colour = plan.cls ? "var(--kt-" + plan.cls + ")" : "var(--warn)";
      const mark = (i, cls) => {
        const r = byI.get(i);
        if (!r) return;
        r.classList.add(cls);
        r.style.setProperty("--ktf", colour);
      };
      if (plan.waiter != null) mark(plan.waiter, waiterCls);
      (plan.span || []).forEach((i) => mark(i, waiterCls));
      plan.producers.forEach((i) => mark(i, prodCls));
    };
    // The hover is where the pointer is now and wins a shared row's colour.
    lay(KTFOCUS.pin, "kt-hl", "kt-prod-pin");
    lay(KTFOCUS.hover, "kt-hov", "kt-prod");
  }

  function setKtimeFocus(focus, opts) {
    const sticky = !!(opts && opts.sticky);
    const insns = (CUR && CUR.insns) || [];
    const plan = focus ? ktimeFocusPlan(insns, focus, effectiveMap()) : null;
    const empty = !plan || (plan.waiter == null && !plan.producers.length
                            && !(plan.span && plan.span.length));
    // a hover's clear of nothing repaints nothing (a hover under a pin only clears its own layer)
    if (!sticky && empty && KTFOCUS.hover == null) return plan;
    KTFOCUS[sticky ? "pin" : "hover"] = empty ? null : plan;
    paintKtimeFocus();
    return plan;
  }

  function ktFmt(x) {
    const n = Math.round(x);
    return n >= 10000 ? (n / 1000).toFixed(0) + "k"
      : n >= 1000 ? (n / 1000).toFixed(1) + "k" : String(n);
  }

  // The hover card's content (and the cell's plain title, line for line): every statistic of the entry, then why and
  // where it was measured. tooltips.js shows it as a card (cardTips below).
  const ktInt = (x) => (typeof x === "number" && isFinite(x) ? Math.round(x) : null);
  // a share short of all never rounds up to 100%
  const ktPct = (k, n) => {
    const p = 100 * k / n;
    return (p > 0 && p < 1 ? "<1" : String(k < n ? Math.min(99, Math.round(p)) : 100)) + "%";
  };
  function ktCard(e, max, n0, none) {
    const v = (e && typeof e === "object") ? e : { cy: e };
    const n = typeof v.n === "number" ? v.n : null;
    const unit = typeof v.n_unit === "string" ? v.n_unit : (n === 1 ? "measurement" : "measurements");
    const grid = [];
    // the statistic the cell shows is marked (the Timeline's SASS cells select)
    const shown = v.stat === "avg" ? "mean" : v.stat === "max" ? "max" : "median";
    const put = (k, x) => { if (x != null) grid.push([k, x, k === shown]); };
    put("median", ktInt(v.med != null ? v.med : ktCy(v)));
    put("mean", ktInt(v.mean));
    put("min", n != null && n >= 2 ? ktInt(v.min) : null);
    put("max", n != null && n >= 2 ? ktInt(v.max) : null);
    const zc = typeof v.zc === "number" ? v.zc : null;
    if (zc != null && n != null && n >= 2 && typeof v.zero === "number") put("no wait", ktPct(v.zero, n));
    put(unit, n);
    const notes = [];
    if (zc != null && (none || (typeof v.zero === "number" && v.zero > 0))) notes.push(zc + " cycles or less is no wait");
    const why = [];
    if (typeof v.cls === "string") why.push("waiting on " + v.cls);
    if (typeof v.share === "number") why.push((v.share * 100).toFixed(1) + "% of the median warp");
    if (max > 0 && !none && n0 != null) why.push("bar " + Math.round(100 * Math.min(1, n0 / max)) + "% of the biggest wait here");
    if (why.length) notes.push(why.join(" · "));
    if (typeof v.loop === "string") notes.push(v.loop);
    if (typeof v.at === "string") notes.push(v.at);
    // One launch made both stamps of this wait, but two shards are two launches: the cell names its shard and prints
    // no residual, because one endpoint's residual is not the pair's.
    if (v.shard != null) notes.push("measured in shard " + v.shard + " (another shard's cell is another launch)");
    return { head: (v.warp != null ? "Warp " + v.warp + ": " : "") + "measured wait, cycles", grid, notes,
             pin: v.pid != null };
  }
  const ktCardText = (c) => [c.head[0].toUpperCase() + c.head.slice(1),
    c.grid.map(([k, x, on]) => k + " " + x + (on ? " (shown)" : "")).join(" · ")].concat(c.notes)
    .concat(c.pin ? ["Click to pin this wait's details (copyable)."] : []).join("\n");
  const ktCardHtml = (c) => `<div class="ktw-head">${esc(c.head)}</div>` +
    `<div class="ktw-grid">${c.grid.map(([k, x, on]) => `<span${on ? ' class="ktw-on"' : ""}>${esc(k)}</span>`
      + `<b${on ? ' class="ktw-on"' : ""}>${esc(x)}</b>`).join("")}</div>` +
    c.notes.map((t) => `<div class="ktw-note">${esc(t)}</div>`).join("") +
    (c.pin ? `<div class="ktw-foot">click to pin (copyable)</div>` : "");

  function ktRange(v) {
    if (!v || typeof v !== "object") return null;
    const n = typeof v.n === "number" ? v.n : null;
    const mn = typeof v.min === "number" && isFinite(v.min) ? v.min : null;
    const mx = typeof v.max === "number" && isFinite(v.max) ? v.max : null;
    if (n == null || n < 2 || mn == null || mx == null || !(mx > mn)) return null;
    const zc = typeof v.zc === "number" ? v.zc : null;
    // a least of ~0 is no wait: `0`, as a row that never waited reads. Its share is the hover's `no wait` and the
    // `med %0` view's slot, never a second number under `min`
    const lo = zc != null && mn <= zc ? "0" : ktFmt(mn);
    return { lo, hi: v.stat === "max" ? "" : ktFmt(mx) };
  }
  // the zero view's right slot: the share of measurements at ~0, blank when none was
  function ktZero(v) {
    if (!v || typeof v !== "object" || typeof v.zc !== "number" || typeof v.zero !== "number") return "";
    const n = typeof v.n === "number" ? v.n : 0;
    return n >= 2 && v.zero > 0 ? ktPct(v.zero, n) : "";
  }
  function ktNone(v) {
    if (!v || typeof v !== "object" || typeof v.zc !== "number") return false;
    const top = typeof v.max === "number" && isFinite(v.max) ? v.max : ktCy(v);
    return top != null && top <= v.zc;
  }

  // `wide`: some row of the listing has a spread, so the zero and range views give every cell their slots and the
  // numbers stay in their columns.
  function ktimeCellHtml(v, max, wide, view) {
    const slots = wide && view === "range" ? " ktc-r" : wide && view === "zero" ? " ktc-z2" : "";
    const n0 = ktCy(v);
    if (n0 == null)
      return `<span class="ktc ktc-none${slots}"></span>`;
    const none = ktNone(v);
    const mid = none ? "0" : ktFmt(n0);
    let txt = esc(mid);
    if (slots === " ktc-r") {
      const rg = none ? null : ktRange(v);
      txt = `<span class="kw-lo">${rg ? esc(rg.lo) : ""}</span><span class="kw-mid">${esc(mid)}</span>`
        + `<span class="kw-hi">${rg ? esc(rg.hi) : ""}</span>`;
    } else if (slots) {
      txt = `<span class="kw-mid">${esc(mid)}</span><span class="kw-z">${esc(none ? "" : ktZero(v))}</span>`;
    }
    const cls = ktCls(v);
    const cc = KT_CLASSES.indexOf(cls) >= 0 ? " ktc-c-" + cls : "";
    const frac = !none && max > 0 ? Math.max(0.04, Math.min(1, n0 / max)) : 0;
    const pid = (v && typeof v === "object" && v.pid != null) ? v.pid : null;
    const tier = ktShareTier(v);
    const tip = ktCardText(ktCard(v, max, n0, none));
    // the threshold behind a share or a least of 0 is the same for every cell, so the header says it (KT_HEAD_TITLE)
    const doubt = none || (!!v && typeof v === "object" && (typeof v.loop === "string" || v.atDoubt === true));
    // the text's heat and bold follow the number it prints, so a cell that reads 0 (a "none" cell, or a wait under
    // half a cycle) is never bright or bold; the bar behind it keeps the measured size
    const printsZero = mid === "0";
    return `<span class="ktc ktc-h${printsZero ? 0 : ktHeat(n0, max)}${cc}${slots}${none ? " ktc-zero" : ""}`
      + `${tier == null ? "" : " ktc-s" + tier}${!printsZero && n0 >= 0.5 * max ? " ktc-top" : ""}" `
      + (pid != null ? `data-pid="${esc(pid)}" role="button" tabindex="0" ` : "")
      + `style="--ktc-f:${(frac * 100).toFixed(1)}%" title="${esc(tip)}"${doubt ? "" : ' data-tip="row"'}>`
      + `${txt}</span>`;
  }

  // The cell's title opens as a card on the title layer's clock and switch (tooltips.js decorate), so a quick pass
  // shows nothing; the plain title stays for a page without the layer. Chained: helptips.js owns decorate too.
  (function cardTips() {
    const KT = typeof window !== "undefined" ? window.KTooltips : null;
    if (!KT) return;
    const prev = KT.decorate;
    KT.decorate = (tip, el) => {
      const cell = el && el.closest ? el.closest("#sass .ktc") : null;
      const row = cell ? cell.closest(".row[data-i]") : null;
      const v = row ? ktimeEntryOfRow(+row.dataset.i) : null;
      tip.classList.toggle("ktw-tip", !!v);
      if (v) tip.innerHTML = ktCardHtml(ktCard(v, ktMaxOf(CUR.flow), ktCy(v), ktNone(v)));
      if (prev) prev(tip, el);
    };
  })();

  // One delegated listener per listing element: the windowed rows are re-rendered without it.
  function wireKtimeCells(el) {
    if (!el || !el.dataset || el.dataset.ktCells) return;
    el.dataset.ktCells = "1";
    const act = (e) => {
      const c = e.target && e.target.closest && e.target.closest(".ktc[data-pid]");
      if (!c) return false;
      const pid = +c.dataset.pid;
      if (!isFinite(pid)) return false;
      const P = window.OutputPane;
      if (!P || !P.pinKtimePoint) return false;
      e.stopPropagation();
      const r = c.getBoundingClientRect();
      P.pinKtimePoint(pid, { x: r.right, y: r.bottom });
      return true;
    };
    el.addEventListener("click", act);
    el.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      if (act(e)) e.preventDefault();
    });
  }

  // Through the flow's idx map, so a label row or a row with no wait answers null, never a neighbour's number.
  function ktimeEntryOfRow(i) {
    if (!CUR || !CUR.flow || !Array.isArray(CUR.flow.ktime_wait)) return null;
    const M = CUR.M || buildIndexMaps(CUR.insns, CUR.flow);
    const idx = (M && M.idxOf && M.idxOf[i] != null) ? M.idxOf[i] : null;
    if (idx == null) return null;
    const v = CUR.flow.ktime_wait[idx];
    return ktCy(v) != null ? v : null;
  }

  // Every cell left of the SASS text is a column (sasscols.js, docs/SASS_COLUMNS.md); modules add theirs with
  // SassCols.register, never by editing rowHtml. Visibility is the layer state, so header, drawer and dialog agree.
  const diffOn = () => !!(window.SassDiff && SassDiff.enabled());
  const MEMORY_ESTIMATE = " This is an estimate: it assumes the whole warp took the branches above the same way and " +
    "every lane loaded.";
  function memoryCellHtml(m) {
    const known = !!m && m.bytes != null, note = known && m.estimate ? MEMORY_ESTIMATE : "";
    const sbs = known ? m.scoreboards.map((n, sb) => (n ? `SB${sb} ${n * 32} B` : "")).filter(Boolean).join(", ") : "";
    const detail = !known
      ? "Not known: this instruction or one above has no control bits, so its loads and waits cannot be followed."
      : m.bytes === 0 ? "No global loads are on their way after this instruction." + note
      : `${note ? "About " : ""}${m.bytes} bytes of global loads per warp (${m.perThread} per thread) are still on ` +
        `their way after this instruction: ${sbs}.` + note;
    // Zero is the common case: an empty cell, so rows with bytes in flight stand out. An estimate ends in "?".
    return `<span class="sf-memory sc-cell sc-memory${known && m.bytes === 0 ? " sf-zero" : ""}" ` +
      `title="${esc(detail)}"${known ? ' data-tip="row"' : ""}>${esc(m ? m.face : "")}</span>`;
  }
  // The column's rows, the serve's answer for the listing drawn with this flow (sasspane.js), or null before it.
  function memOf(flow) {
    const M = flow ? mapCache.get(flow) : null;
    const a = M && window.SassPane ? SassPane.answer(flow, M.insns) : null;
    return a ? a.memory : null;
  }
  // Why the serve was never asked, for a listing too big to post (sasspane.js): the column says so in every row.
  function memTooBig(flow) {
    const M = flow ? mapCache.get(flow) : null, e = M && window.SassPane ? SassPane.peek(flow, M.insns) : null;
    return e && e.st === "err" && e.code === "too_large" ? e.err : null;
  }
  // Some row of the listing has bytes in flight, or a count it cannot know ("?"): the column has something to say.
  const memAny = new WeakMap();
  function memoryAny(rows) {
    if (!memAny.has(rows)) memAny.set(rows, rows.some((m) => m && (m.bytes == null || m.bytes > 0)));
    return memAny.get(rows);
  }
  // Why the column is not drawn: the serve's answer is not in, or says nothing.
  function memoryWhy(flow) {
    if (diffOn()) return "not in diff mode";
    const M = flow ? mapCache.get(flow) : null, e = M && window.SassPane ? SassPane.peek(flow, M.insns) : null;
    if (!e || e.st === "wait") return "the serve has not answered for this listing yet";
    if (e.st === "err") return "the serve could not say: " + e.err;
    return "no global-load bytes in flight anywhere in this listing";
  }
  const ktStat = () => (window.OutputPane && OutputPane.ktimeStat ? OutputPane.ktimeStat() : "median");
  const ktSetStat = (v) => { if (window.OutputPane && OutputPane.setKtimeStat) OutputPane.setKtimeStat(v); };
  const KT_WORD = { avg: "avg", max: "max" };          // the median (and "both") reads med
  const KT_STAT_WORDS = { avg: "Mean", max: "Longest", median: "Median", both: "Median" };
  // At most 90 characters with the longest stat word (tests/test_sass_waits_ui.py). z: Ktimeline.ZERO_CY.
  const KT_HEAD_TITLE = {
    one: () => " wait before this row, cycles; blank: not measured. Click: min, max; a cell pins it",
    zero: (z) => ` wait, then the share at ${z} cycles (no wait). Click: min, max too; a cell pins it`,
    range: (z) => ` wait, min to max in cycles; ${z} reads 0. Click: the number alone; a cell pins it`,
  };
  const ktZeroWords = () => (window.Ktimeline && typeof Ktimeline.ZERO_CY === "number" ? "≤" + Ktimeline.ZERO_CY : "~0");
  function ktHeadHtml(stat, view) {
    const mid = `<span class="kw-mid sc-flipword">${KT_WORD[stat] || "med"}</span>`;
    if (view === "zero") return `<span class="kw-h">${mid}<span class="kw-z">%0</span></span>`;
    return `<span class="kw-h"><span class="kw-lo">min</span>${mid}`
      + `<span class="kw-hi">${stat === "max" ? "" : "max"}</span></span>`;
  }
  // The columns menu's views: the statistic and the face together (the Timeline's select still moves the statistic).
  const KT_MENU = [["med", "median", "one"], ["med %0", "median", "zero"], ["min med max", "median", "range"],
                   ["avg", "avg", "one"], ["max", "max", "one"]];
  const BUILTIN_COLS = [
    { id: "diff", label: "Δ", order: 5, fixed: true, menu: false, sel: ".sdm",
      align: "center", title: "How this row differs from the pinned reference",
      available: (flow, o, base) => !!(base && base.SD),
      cell: (c) => c.SD.markCellHtml(c.dm),
      refCell: (c) => c.refMark || "" },
    { id: "num", label: "#", order: 10, fixed: true, sel: ".g-addr", align: "left",
      title: "Instruction number, from 1; labels are not counted",
      flip: { get: () => !KSettings.get("sass.instructionNumbers"),
              set: (hexOn) => KSettings.set("sass.instructionNumbers", !hexOn),
              label: (hexOn) => (hexOn ? "addr" : "#"),
              title: (hexOn) => (hexOn ? "Hex address; click for instruction numbers"
                : "Instruction number; click for hex addresses") },
      options: { get: () => (KSettings.get("sass.instructionNumbers") ? "num" : "hex"),
                 set: (v) => KSettings.set("sass.instructionNumbers", v === "num"),
                 list: [["num", "#"], ["hex", "hex"]] },
      note: "instruction number or hex address",
      cell: (c) => Panes.addressCellHtml(c.ins, c.idx == null
        ? Panes.instructionNumber(c.opts.insns, c.i) : c.idx + 1),
      refCell: (c) => Panes.addressCellHtml(c.row, c.ordinal,
        `reference address ${hex(c.row.addr || 0)}`) },
    { id: "ctrl", label: "ctrl", order: 20, sel: ".cg", align: "left", layer: "ctrl",
      title: CTRL_TITLE, note: "scoreboard set · waits",
      keyTitle: "control bits, left to right",
      parts: CTRL_PARTS,
      setting: () => (diffOn() ? "sass.diffCtrl" : "sass.ctrlGutter"),
      watch: ["sass.ctrlGutter", "sass.diffCtrl"],
      // the sub-fields in their colours (the default), or in muted grey
      options: { get: () => (KSettings.get("sass.ctrlColours") === false ? "grey" : "colours"),
                 set: (k) => KSettings.set("sass.ctrlColours", k === "colours"),
                 list: [["grey", "grey"], ["colours", "colours"]] },
      cell: (c) => ctrlCellHtml(c.idx != null ? (c.flow.ctrl || [])[c.idx] : null),
      rowClass: (c) => (c.SD && c.dm && c.dm.a != null &&
        c.SD.ctrlDiffers(c.i, c.idx != null ? (c.flow.ctrl || [])[c.idx] : null)
        ? "sd-ctrl-diff" : ""),
      refCell: (c) => ctrlCellHtml(c.ctrl) },
    { id: "live", label: "live", order: 30, sel: ".lvc", layer: "live", defaultOn: false,
      title: "Registers in use at this instruction",
      note: "registers in use per row",
      setting: { id: "sass.liveDisplay", on: (v) => v === "total" || v === "both",
                 to: (on, v) => (on ? (v === "full" || v === "both" ? "both" : "total")
                   : (v === "full" || v === "both" ? "full" : "none")) },
      available: () => !diffOn(),
      why: () => "not in diff mode",
      cell: (c) => {
        const n = c.idx != null ? (c.flow.live_counts || [])[c.idx] : null;
        return `<span class="lvc sc-cell sc-live">${n != null ? esc(n) : ""}</span>`;
      } },
    { id: "memory", label: "B in flight", short: "bytes", order: 50, sel: ".sf-memory", layer: "memory",
      title: "Bytes of global loads per warp still on their way after this row (512? is an estimate)",
      note: "global-load bytes per warp",
      setting: "sass.memoryFlight",
      // the bytes in blue (the default), or in the muted grey of the pipe column's names
      options: { get: () => (KSettings.get("sass.memoryBlue") === false ? "grey" : "blue"),
                 set: (k) => KSettings.set("sass.memoryBlue", k === "blue"),
                 list: [["grey", "grey"], ["blue", "blue"]] },
      // a listing where no row has a byte in flight shows no column of blanks
      available: (flow) => {
        if (diffOn()) return false;
        const rows = memOf(flow);
        return rows ? memoryAny(rows) : !!memTooBig(flow);
      },
      why: memoryWhy,
      cell: (c) => {
        const rows = memOf(c.flow), big = rows ? null : memTooBig(c.flow);
        return big == null ? memoryCellHtml((rows || [])[c.i])
          : `<span class="sf-memory sc-cell sc-memory" title="${esc("Not counted: " + big + ".")}">` +
            `${c.idx == null ? "" : "?"}</span>`;
      } },
    { id: "wait", label: "wait", order: 60, sel: ".ktc", layer: "ktime",
      title: "Measured wait before this row issued, in cycles (Warp timeline)",
      note: "measured wait cycles (Warp timeline)",
      setting: "sass.ktimeGutter",
      available: (flow) => !diffOn() && !!(flow && Array.isArray(flow.ktime_wait)),
      why: () => (diffOn() ? "not in diff mode" : "no timeline capture matches this listing"),
      header: (h) => {
        const view = ktView();
        return h.flow && h.flow.ktime_range && view !== "one" ? ktHeadHtml(ktStat(), view) : null;
      },
      // the label flips the number alone and min · number · max
      flip: { get: () => ktView() === "range",
              set: (on) => ktSetView(on ? "range" : "one"),
              label: () => KT_WORD[ktStat()] || "wait",
              title: () => (KT_STAT_WORDS[ktStat()] || "Median") + KT_HEAD_TITLE[ktView()](ktZeroWords()) },
      // a pair the Timeline's select made (avg with min and max, both) lights none
      options: { get: () => { const st = ktStat(), vw = ktView();
                              const m = KT_MENU.find(([, s1, v1]) => s1 === st && v1 === vw);
                              return m ? m[0] : null; },
                 set: (k) => { const m = KT_MENU.find(([l]) => l === k);
                               if (m) { ktSetView(m[2]); ktSetStat(m[1]); } },
                 list: KT_MENU.map(([l]) => [l, l]) },
      // A long wait is marked in its own cell only (its heat, its bar, bold at half the longest: ktc-top), never on the
      // whole row, because row highlights are kept for other things.
      cell: (c) => ktimeCellHtml(c.idx != null ? c.flow.ktime_wait[c.idx] : null,
                                 ktMaxOf(c.flow), !!c.flow.ktime_range, ktView()) },
    { id: "pipe", label: "pipe", order: 90, sel: ".sass-pipeline", align: "left", always: true,
      title: "The pipeline each instruction issues to",
      note: "issue pipeline",
      setting: { id: "sass.pipeline", on: (v) => v === "text", to: (on) => (on ? "text" : "off") },
      // the names grey (the default: one colour per pipe was louder than the code), or in their pipes' colours
      options: { get: () => (KSettings.get("sass.pipeColours") ? "colours" : "grey"),
                 set: (k) => KSettings.set("sass.pipeColours", k === "colours"),
                 list: [["grey", "grey"], ["colours", "colours"]] },
      available: () => typeof document !== "undefined" && document.body &&
        document.body.classList.contains("pipe-known"),
      why: () => "no pipeline data for this kernel",
      cell: (c) => (Panes.pipelineCellHtml ? Panes.pipelineCellHtml(c.ins, c.writes) : ""),
      refCell: (c) => (Panes.pipelineCellHtml ? Panes.pipelineCellHtml(c.row) : "") },
    { id: "stall", label: "S/Y", order: 95, sel: ".sc-stall", align: "left",
      title: STALL_TITLE, note: "stall cycles; Y: the warp yields",
      keyTitle: "stall, and the yield bit", parts: STALL_PARTS,
      // the stall tiers in their colours (the default), or in muted grey
      options: { get: () => (KSettings.get("sass.stallColours") === false ? "grey" : "colours"),
                 set: (k) => KSettings.set("sass.stallColours", k === "colours"),
                 list: [["grey", "grey"], ["colours", "colours"]] },
      cell: (c) => stallCellHtml(c.idx != null ? (c.flow.ctrl || [])[c.idx] : null,
        c.SD && c.dm && c.dm.a != null && c.SD.refCtrlAt ? c.SD.refCtrlAt(c.i) : null),
      refCell: (c) => stallCellHtml(c.ctrl) },
  ];
  // The stall column has no layer listener of its own: the registry's change re-renders it.
  const OWN = new Set(BUILTIN_COLS.filter((c) => c.id !== "stall").map((c) => c.id));
  if (window.SassCols) {
    BUILTIN_COLS.forEach((c) => SassCols.register(c));
    SassCols.onChange((id) => { if ((!OWN.has(id) || id === "narrow") && rerender) rerender(); });
  }
  if (window.KSettings && KSettings.on && KSettings.spec && KSettings.spec("sass.waitsView"))
    KSettings.on("sass.waitsView", () => { if (rerender) rerender(); });
  // Cached per layers snapshot: a render passes the same object to every row it paints.
  const colPlanCache = new WeakMap();
  function colPlan(flow, layers, opts, SD) {
    const ver = window.SassCols ? SassCols.version() : 0;
    const key = (layers && typeof layers === "object") ? layers : null;
    const hit = key && colPlanCache.get(key);
    if (hit && hit.flow === flow && hit.ver === ver && hit.SD === SD) return hit.cols;
    const base = { flow, opts, layers: layers || {}, SD };
    let cols;
    if (window.SassCols) cols = SassCols.plan(base);
    else {
      cols = BUILTIN_COLS.filter((c) => {
        if (c.always) return true;
        const on = c.layer ? !!(layers && layers[c.layer]) : true;
        return on && (!c.available || c.available(flow, opts || {}, base));
      });
      cols.x = new Map();
    }
    if (key) colPlanCache.set(key, { flow, ver, SD, cols });
    return cols;
  }
  function colCells(ctx, cols) {
    if (window.SassCols) return SassCols.cellsHtml(ctx, cols);
    let h = "";
    for (const c of cols) {
      h += c.cell(ctx) || "";
      if (c.rowClass) { const k = c.rowClass(ctx); if (k) ctx.rowCls += " " + k; }
    }
    return h;
  }
  function colRefCells(ctx, cols) {
    if (window.SassCols) return SassCols.refCellsHtml(ctx, cols);
    return cols.map((c) => (c.refCell ? c.refCell(ctx) : "")).join("");
  }
  const diffCtx = () => ((window.SassDiff && SassDiff.enabled() && SassDiff.current() &&
                          SassDiff.current().model) ? SassDiff : null);

  // A block's label as its author named it in inline SASS, {name, file, line}, or null for nvdisasm's own name
  // (sasslabels.js). A named label row shows both names, because the SASS text and the tools keep nvdisasm's.
  const labelName = (insns, flow, label) => (window.SassLabels && insns ? SassLabels.of(insns, flow, label) : null);
  function labelHtml(label, named) {
    if (!named) return esc(label) + ":";
    return `<span class="lp-named" title="${esc(SassLabels.tip(named, label))}" data-tip="row">${esc(named.name)}:</span> ` +
      `<span class="lp-nvname">${esc(label)}:</span>`;
  }
  // The same row as plain text: the search finds in this what it marks in the drawn row (sasssearch.js textFor).
  function labelText(insns, label) {
    const named = CUR && CUR.insns === insns ? labelName(insns, CUR.flow, label) : null;
    return (named ? named.name + ": " : "") + label + ":";
  }

  // inert: [column, item] draws one of that column's inert rows next to row i instead of the row (inertAround).
  function rowHtml(ins, i, flow, layers, opts, inert) {
    opts = opts || (CUR && CUR.opts) || {};
    const parts = opts.parts || null;
    const SD = diffCtx();
    const dm = SD ? SD.markOf(i) : null;
    if (ins.label != null)
      return `<div class="row lp-label${dm ? " sd-" + dm.kind : ""}">${SD ? SD.markCellHtml(dm) : ""}` +
        `<span class="code">${labelHtml(ins.label, labelName(opts.insns || (CUR && CUR.insns), flow, ins.label))}</span></div>`;
    const M = buildIndexMaps((opts.insns || (CUR && CUR.insns)) || [ins], flow);
    const idx = (M.idxOf && M.idxOf[i] != null) ? M.idxOf[i] : null;
    const writes = idx == null ? ins.dests : [...M.rwAt(idx)].filter(([, kind]) => kind === 0 || kind === 2).map(([bit]) => flow.regs[bit]);
    const ctx = { ins, i, idx, flow, opts, layers, M, SD, dm, writes, rowCls: "", endHtml: "" };
    const cells = colCells(ctx, colPlan(flow, layers, opts, SD));
    // An inert row has no data-i, so nothing joins to it. Its left cells are row i's own, hidden, so its empty text
    // starts where row i's does whatever the columns' widths; the owning column draws its cell right of the text.
    if (inert) {
      const [col, item] = inert, k = col.inertClass ? col.inertClass(item) : "";
      return `<div class="row lp-untracked sc-inert${k ? " " + k : ""}"><span class="sc-inert-cells">${cells}</span>` +
        `<span class="tick"></span><span class="code"></span>${col.inertCell(item) || ""}</div>`;
    }
    let text = esc(ins.sass != null ? ins.sass : (ins.text || ""));
    if (Panes.sassCodeHtml) text = Panes.sassCodeHtml(ins, opts.wrap);
    else if (opts.wrap) text = opts.wrap(text, ins);
    if (Panes.opcodeIsaWrap) text = Panes.opcodeIsaWrap(text, ins, writes);
    if (Panes.registerRolesHtml) text = Panes.registerRolesHtml(text, ins, writes, idx == null ? ins.srcs : [...M.rwAt(idx)].filter(([, kind]) => kind === 1 || kind === 2).map(([bit]) => flow.regs[bit]));
    let rowCls = "";
    if (SD && dm) { rowCls += " sd-" + dm.kind; text = SD.markRegSpans(text, dm); }
    // A row the ktime engine inserted: the reader must see which rows are not theirs.
    if (ins.ktime_new) rowCls += " kt-ins";
    // A quick build's row on nvcc's statement line (pipeline_rows.py quick_rows): its number cell is marked.
    if (ins.plain) rowCls += " lp-plain";
    rowCls += ctx.rowCls;
    const mvAttr = (dm && dm.mv != null) ? ` data-sd-mv="${dm.mv}"` : "";
    const base = (ins.part != null && parts && parts[ins.part])
      ? `<div class="row${rowCls}" data-part="${ins.part}" data-i="${i}"${mvAttr}>`
      : `<div class="row lp-untracked${rowCls}" data-i="${i}"${mvAttr}>`;
    return base + cells + `<span class="tick"></span><span class="code">${text}</span>${ctx.endHtml}</div>`;
  }

  // The inert rows that the drawn columns hang before and after row i ({before, after}: [column, item] pairs), or null.
  // A column with `around(insns, i)` adds them (the comments column's comment-only lines, sasscomments.js).
  const inertCols = (cols) => cols.inert || (cols.inert = cols.filter((c) => typeof c.around === "function"));
  function inertAround(insns, i, flow, layers, opts) {
    if (!window.SassCols) return null;
    let out = null;
    for (const c of inertCols(colPlan(flow, layers, opts, diffCtx()))) {
      let a = null;
      try { a = c.around(insns, i); } catch (e) { console.error("SassCols around", c.id, e); }
      if (!a) continue;
      out = out || { before: [], after: [] };
      for (const x of a.before || []) out.before.push([c, x]);
      for (const x of a.after || []) out.after.push([c, x]);
    }
    return out;
  }
  // Whether any drawn column hangs inert rows: a listing without one asks no row.
  function hasInert(flow, layers, opts) {
    return !!window.SassCols && inertCols(colPlan(flow, layers, opts, diffCtx())).length > 0;
  }

  // Inert (no data-i, data-part or register spans): reference rows are not rows of this artifact, so nothing joins to them.
  function delRowHtml(e, L) {
    const { row, ctrl, ordinal } = SassDiff.refRowOf(e);
    if (!row) return "";
    if (row.label != null)
      return `<div class="row lp-label sd-ref sd-del"><span class="sdm sd-m-del" ` +
        `title="Label only in the reference" data-tip="help">−</span><span class="code">${esc(row.label)}:</span></div>`;
    const kind = e.kind === "moved" ? "moved" : "del";
    const title = kind === "moved"
      ? "Moved: the same instruction now sits elsewhere in the current SASS (blue row); approximate"
      : "Removed: in the reference, not in the current SASS";
    const refMark = `<span class="sdm sd-m-${kind}" title="${esc(title)}" data-tip="help">${kind === "moved" ? "↕" : "−"}</span>`;
    // The same columns as the current rows, so nothing shifts.
    const cur = CUR && CUR.flow ? CUR.flow : null;
    const cells = colRefCells({ ref: true, e, row, ctrl, ordinal, kind, refMark, layers: L },
                              colPlan(cur, L, CUR ? CUR.opts : {}, diffCtx()));
    const mv = e.mv != null ? ` data-sd-mv="${e.mv}"` : "";
    return `<div class="row lp-untracked sd-ref sd-${kind}"${mv}>${cells}` +
      `<span class="tick"></span><span class="code">${esc(row.sass != null ? row.sass : (row.text || ""))}</span></div>`;
  }
  // budget caps the removed rows at one anchor: the render bound must hold when the reference side is huge too.
  function diffRowsBefore(i, L, budget) {
    if (!window.SassDiff || !SassDiff.enabled()) return "";
    const dels = SassDiff.delsBefore(i);
    if (!dels.length) return "";
    L = L || layers();
    const lim = budget == null ? dels.length
      : Math.max(0, Math.min(dels.length, budget));
    let html = "";
    for (let k = 0; k < lim; k++) html += delRowHtml(dels[k], L);
    if (dels.length > lim)
      html +=  `<div class="row lp-untracked sd-ref"><span class="code">${/* not a wait: an abbreviated value or static text. */ "&hellip;"} ` +
        `${(dels.length - lim).toLocaleString()} more removed reference ` +
        `rows (render cap)</span></div>`;
    return html;
  }

  // named: the head block's label as its author named it in inline SASS (labelName), said before nvdisasm's name.
  function bsepHtml(g, named) {
    const n = g.last - g.first + 1;
    const many = g.tail > g.head;
    const name = many ? `B${g.head}\u2013B${g.tail}` : `B${g.head}`;
    return `<div class="row sf-bsep"><span class="sf-bchip" data-tip="row" title="basic block` +
      `${many ? "s " + g.ids.map(i => "B" + i).join(", ") : " B" + g.head}` +
      `${g.label ? " (" + (named ? esc(named.name) + ", " : "") + esc(g.label) + ")" : ""} — ${n} inst` +
      `${many ? " · shown as one: each falls through to the next, and nothing else jumps in" : ""}` +
      `${g.loop_header ? " · loop header" : ""}">${name}` +
      `${g.loop_header ? '<span class="sf-bloop">↺</span>' : ""}</span>` +
      `<span class="sf-brule"></span></div>`;
  }

  // The columns fit the listing, so they hold no empty space, set on the listing before its rows paint so
  // nothing moves after: # is as wide as the biggest number or address of the listing (or its diff reference), the
  // ctrl column drops a sub-cell no row uses and narrows its wait cell to the widest wait. Diff mode keeps every
  // sub-cell (a reference row may use one this listing does not). The pipe column fits its names when they arrive
  // (panes_sass.js).
  function fitColumns(insns, flow) {
    const el = document.getElementById("sass");
    if (!el) return;
    // a diff's reference rows show the reference's own numbers and addresses: # fits the larger of the two
    const span = (rows) => {
      let n = 0, top = 0;
      for (const ins of rows || []) if (ins && ins.label == null) { n++; if ((ins.addr || 0) > top) top = ins.addr || 0; }
      return [n, top];
    };
    const [n0, t0] = span(insns), ref = diffOn() && window.SassDiff && SassDiff.refInsns ? SassDiff.refInsns() : null;
    const [n1, t1] = ref ? span(ref) : [0, 0];
    const nums = !!(window.KSettings && KSettings.get("sass.instructionNumbers"));
    el.style.setProperty("--sc-num-ch", String(nums ? String(Math.max(1, n0, n1)).length : hex(Math.max(t0, t1)).length));
    let wb = diffOn(), rb = diffOn(), q = diffOn() ? CtrlWait.CELL_CHARS : 0;
    if (!diffOn()) for (const c of (flow && flow.ctrl) || []) {
      if (!c) continue;
      if (c[2] !== 7) wb = true;
      if (c[3] !== 7) rb = true;
      if (q < CtrlWait.CELL_CHARS) q = Math.max(q, CtrlWait.text(CtrlWait.bitsOfMask(c[4])).length);
    }
    el.style.setProperty("--sc-cgw", wb ? "2.8ch" : "0px");
    el.style.setProperty("--sc-cgr", rb ? "2.8ch" : "0px");
    el.style.setProperty("--sc-cgq", q ? (q + 0.5) + "ch" : "0px");
    el.classList.toggle("sc-no-wb", !wb);
    el.classList.toggle("sc-no-rb", !rb);
    el.classList.toggle("sc-no-q", !q);
    // the bytes column is as wide as its biggest count (an estimate's trailing "?" included), and never narrower
    // than its short label (`bytes`)
    const rows = memOf(flow);
    MEM_DRAWN = { flow, has: !!rows || !!memTooBig(flow) };
    let mem = 4;
    for (const m of rows || []) if (m && m.bytes) mem = Math.max(mem, m.face.length);
    el.style.setProperty("--sc-mem-ch", String(mem));
    if (Panes.fitPipeColumn) Panes.fitPipeColumn(insns);
  }
  // The listing on screen was drawn before the serve's bytes column came in (its hold ran out): draw it again.
  let MEM_DRAWN = null;
  // The answer may have been asked for another flow with the same request (a rebuild of the same rows): the listing on
  // screen is the one checked.
  // An answer for a column that is off (the range readout asked) draws nothing, so it redraws nothing. A listing too
  // big to post draws its reason in the column ("?").
  document.addEventListener("kscope:sass-pane", () => {
    const flow = CUR && CUR.flow;
    if (!flow || !MEM_DRAWN || MEM_DRAWN.flow !== flow || MEM_DRAWN.has || !(memOf(flow) || memTooBig(flow))) return;
    if (window.SassPane && SassPane.wanted && !SassPane.wanted()) return;
    const pane = document.getElementById("sassPane");
    if (!rerender || (pane && pane.classList.contains("sass-editing"))) return;
    requestAnimationFrame(() => { if (CUR && CUR.flow === flow && MEM_DRAWN && !MEM_DRAWN.has) rerender(); });
  });
  // A listing with no flow (Panes.renderInsns) is not fitted: the widths go back to their CSS defaults.
  function unfitColumns() {
    const el = document.getElementById("sass");
    if (!el) return;
    for (const v of ["--sc-num-ch", "--sc-cgw", "--sc-cgr", "--sc-cgq", "--sc-mem-ch"]) el.style.removeProperty(v);
    el.classList.remove("sc-no-wb", "sc-no-rb", "sc-no-q");
  }
  if (window.KSettings && KSettings.on) KSettings.on("sass.instructionNumbers", () => {
    if (!CUR) return;
    fitColumns(CUR.insns, CUR.flow);
    if (window.SassCols && SassCols.refresh) SassCols.refresh();
  });

  function renderList(el, insns, flow, opts) {
    opts = Object.assign({}, opts, { insns });
    const M = buildIndexMaps(insns, flow);
    if (CUR?.insns !== insns) lastLiveRow = heldRow = null;
    CUR = { flow, insns, M, opts };
    applyKtimeWaits(flow, insns);   // the held ktime capture, if it is ours
    if (window.SassDiff) SassDiff.prepare(insns, flow);     // diff-vs-ref context (no-op when off)
    fitColumns(insns, flow);        // after the diff's reference, whose numbers # must fit too
    const L = layers();
    if (window.SassCols) SassCols.setPlan(colPlan(flow, L, opts, diffCtx()), { flow, opts, layers: L });
    // One render item per painted row (separator, removed diff row, a column's inert row or instruction); rowwin.js
    // paints only those near the scrollport. itemOf maps data-i back, since an item index is not an instruction index.
    const diff = !!(window.SassDiff && SassDiff.enabled());
    const inert = hasInert(flow, L, opts);
    const items = [], itemOf = new Int32Array(insns.length);
    for (let i = 0; i < insns.length; i++) {
      const b = M.blockStartArr.get(i);
      if (b) items.push(["b", b]);
      if (diff) for (const d of SassDiff.delsBefore(i)) items.push(["d", d]);
      const around = inert ? inertAround(insns, i, flow, L, opts) : null;
      if (around) for (const x of around.before) items.push(["c", [i, x]]);
      itemOf[i] = items.length;
      items.push(["r", i]);
      if (around) for (const x of around.after) items.push(["c", [i, x]]);
    }
    if (diff) for (const d of SassDiff.delsBefore(insns.length)) items.push(["d", d]);
    CUR.itemOf = itemOf;
    let firstPart = null;              // part -> item index (built on demand)
    el.classList.add("lp-rows");
    el.classList.remove("sf-blocks");
    el.classList.toggle("sd-on", !!L.diff);
    RowWin.mount(el, {
      count: items.length,
      keep: opts.keep,
      kind: (k) => (items[k][0] !== "r" ? items[k][0]
        : insns[items[k][1]].label != null ? "label" : "row"),
      html: (k) => {
        const [t, a] = items[k];
        return t === "b" ? bsepHtml(a, labelName(insns, flow, a.label)) : t === "d" ? delRowHtml(a, L)
          : t === "c" ? rowHtml(insns[a[0]], a[0], flow, L, opts, a[1])
          : rowHtml(insns[a], a, flow, L, opts);
      },
      itemOf: (i) => (i >= 0 && i < insns.length ? itemOf[i] : -1),
      locate: (p) => {
        if (!firstPart) {
          firstPart = new Map();
          for (let i = 0; i < insns.length; i++) {
            const q = insns[i].part;
            if (q != null && !firstPart.has(q)) firstPart.set(q, itemOf[i]);
          }
        }
        const k = firstPart.get(p);
        return k == null ? -1 : k;
      },
    });
    if (window.SassDiff) SassDiff.paintSummary();
    repaintLiveBar();
    Panes.wireHover(el);
    wireKtimeCells(el);
    // A re-render replaced every row node: paint the ktime pin back.
    paintKtimeFocus();
  }

  // The header's diff control (sassdiff.js) is mounted with the first listing and repainted with the layers. The
  // "show pipe" and "B in flight" boxes that the drawer had are the columns menu's own (sasscols.js): the pipe and
  // bytes columns are columns like the others, so since 2026-12-03 they are switched in one place.
  let layersWired = false;
  function wireLayers() {
    if (!layersWired && window.SassDiff) {
      SassDiff.mountCtl();
      SassDiff.setRenderer(() => { paintCtl(); if (rerender) rerender(); });
    }
    layersWired = true;
    paintCtl();
  }
  function paintCtl() {
    if (layersWired && window.SassDiff) SassDiff.paintSummary();   // (also paints the checkbox)
  }
  if (window.Panes && Panes.onSettingsChange) Panes.onSettingsChange(paintCtl);
  function layers() {
    const diffOn = !!(window.SassDiff && SassDiff.enabled());
    return { view: state.view,
             ctrl: diffOn ? !!state.dctrl : state.ctrl,
             live: !diffOn && (state.live === "total" || state.live === "both"),     // live counts are per-side; off in diff mode
             // Measured waits belong to one build's capture; reference rows have none.
             ktime: diffOn ? false : state.ktime,
             memory: !diffOn && state.memory,
             deps: sassDeps(), diff: diffOn };
  }

  // A token can stand for several registers (R4.64, a .128 load); it also wears rm-wide.
  function markRegTokens(row, reg, role, cls) {
    if (!row) return;
    row.querySelectorAll(".reg[data-reg]").forEach(t => {
      const words = role === "write" ? t.dataset.writeRegs : t.dataset.readRegs;
      const list = words != null ? words.split(" ").filter(Boolean) : null;
      const matches = list != null ? list.includes(reg)
        : t.dataset.reg === reg && (t.dataset.role === role || t.dataset.role === "readwrite");
      if (matches) regMarks.add(t, cls, ...(list && list.length > 1 ? ["rm-wide"] : []));
    });
  }

  const linearGraphs = new WeakMap();
  function linearGraph(insns) {
    let graph = linearGraphs.get(insns);
    if (graph) return graph;
    const defs = new Map(), depsByUse = new Map(), depsByDef = new Map();
    insns.forEach((ins, i) => {
      if (ins.label != null) return;
      for (const reg of ins.srcs || []) {
        const d = defs.get(reg);
        if (d == null) continue;
        if (!depsByUse.has(i)) depsByUse.set(i, []);
        if (!depsByDef.has(d)) depsByDef.set(d, []);
        depsByUse.get(i).push([d, reg]); depsByDef.get(d).push([i, reg]);
      }
      for (const reg of ins.dests || []) defs.set(reg, i);
    });
    graph = {depsByUse, depsByDef};
    linearGraphs.set(insns, graph);
    return graph;
  }
  function applyInstructionDeps(arrI, insns) {
    const exact = CUR && CUR.insns === insns;
    const M = exact ? CUR.M : linearGraph(insns);
    const idx = exact ? M.idxOf[arrI] : arrI;
    if (idx == null || !insns[arrI] || insns[arrI].label != null) return;
    const rowOf = k => sassRow(exact ? M.arrOf[k] : k);
    const regOf = rb => exact ? CUR.flow.regs[rb] : rb;
    (M.depsByUse.get(idx) || []).forEach(([d, rb]) => {
      markRegTokens(rowOf(d), regOf(rb), "write", "ins-input");
      markRegTokens(rowOf(idx), regOf(rb), "read", "ins-input");
    });
    (M.depsByDef.get(idx) || []).forEach(([u, rb]) => {
      markRegTokens(rowOf(idx), regOf(rb), "write", "ins-output");
      markRegTokens(rowOf(u), regOf(rb), "read", "ins-output");
    });
    // Each instruction is visited once, back edges included, so loops terminate.
    const seen = new Set([idx]), pending = [idx];
    for (let at = 0; at < pending.length; at++) {
      for (const [u] of M.depsByDef.get(pending[at]) || []) {
        if (seen.has(u)) continue;
        seen.add(u); pending.push(u);
        regMarks.add(rowOf(u), "ins-dependent");
      }
    }
  }

  // Producers are every reaching def of (i, R) over the CFG; consumers share those defs. Exact: the linear-scan
  // approximation lives in app.js for flow-less artifacts only.
  function applyDefUseExact(arrI, R, role) {
    if (!CUR) return false;
    const { M } = CUR;
    const idx = M.idxOf[arrI];
    if (idx == null) return false;
    const rb = M.regbit[R];
    const rowOf = (k) => sassRow(M.arrOf[k]);
    let producers = [];

    if (rb != null) {
      const mk = M.rwAt(idx).get(rb);
      const readsHere = role ? role !== "write" : mk === 1 || mk === 2;
      const writesHere = role ? role !== "read" : mk === 0;
      if (readsHere)
        producers = (M.depsByUse.get(idx) || []).filter(d => d[1] === rb).map(d => d[0]);
      // An explicit destination selects its new value; the source occurrence on an RMW selects only incoming defs.
      if (writesHere) producers = [...new Set([...producers, idx])];
      const consumers = new Set();
      producers.forEach(d => {
        (M.depsByDef.get(d) || []).forEach(([u, urb]) => {
          if (urb === rb) consumers.add(u);
        });
      });
      producers.forEach(d => {
        const r = rowOf(d);
        if (r) {
          regMarks.add(r, "dfx-prod");
          markRegTokens(r, R, "write", "dfx-def");
        }
      });
      consumers.forEach(u => {
        const r = rowOf(u);
        if (r) {
          regMarks.add(r, "dfx-cons");
          markRegTokens(r, R, "read", "dfx-use");
        }
      });
      if (readsHere) markRegTokens(rowOf(idx), R, "read", "dfx-use");
    }
    return true;
  }

  function clearFlowHl() { sbxMarks.clear(); liveMarks.clear(); }

  // The register view (#livebar): the registers of the hovered or pinned row, listed as used (default), live (a fixed
  // line count set by the busiest instruction) or all (every register ever live, dead ones greyed).
  const REG_CLS = (r) => r.startsWith("UR") ? "ur" : r.startsWith("UP") ? "up" : r.startsWith("P") ? "p" : "r";
  const VIEWS = ["used", "live", "all"];
  const VIEW_TITLE = {
    used: "The registers this instruction reads or writes",
    live: "Every register live after this instruction",
    all: "Every register the function holds live, dead ones greyed",
  };
  const LEGEND = "green + written, pink ± read and written, blue read and still live, " +
    "red × read for the last time; click (or Enter) selects one";

  // The whole cast keeps a fixed box per register so the eye can follow one down the listing; every box has one width
  // so the grid never re-flows.
  const REG_ORDER = { r: 0, ur: 1, p: 2, up: 3 };
  function regKey(x) {
    const m = /^(UR|UP|R|P)(\d+)$/.exec(x);
    return m ? REG_ORDER[REG_CLS(x)] * 100000 + (+m[2]) : 999999;
  }
  function regUniverse(flow) {
    const live = flow && flow.live;
    if (!live || typeof live !== "object") return null;
    const all = Object.keys(live).sort((a, b) => regKey(a) - regKey(b));
    return { r: all.filter((x) => REG_CLS(x) === "r"),
             u: all.filter((x) => REG_CLS(x) !== "r"), all };
  }
  // The largest column count that fits, reduced while the row count stays the same: 30 boxes in a 17-wide bar render 15+15.
  function balancedCols(count, avail, boxPx) {
    const fits = Math.max(1, Math.floor(avail / boxPx));
    if (count <= fits) return Math.max(1, count);
    const rows = Math.ceil(count / fits);
    let n = fits;
    while (n > 1 && Math.ceil(count / (n - 1)) === rows) n -= 1;
    return n;
  }
  // An exact bound: one sweep over the intervals widened one row to the left, merged per register.
  function maxLiveOf(M, flow) {
    if (M.maxLive != null) return M.maxLive;
    const n = M.arrOf.length, diff = new Int32Array(n + 2);
    Object.values(flow.live || {}).forEach((ivs) => {
      const w = (ivs || []).filter(([s, e]) => s >= 0 && s < n && e >= s)
        .map(([s, e]) => [Math.max(0, s - 1), Math.min(e, n - 1)])
        .sort((a, b) => a[0] - b[0]);
      let cs = -1, ce = -1;
      for (const [s, e] of w) {
        if (cs >= 0 && s <= ce + 1) { ce = Math.max(ce, e); continue; }
        if (cs >= 0) { diff[cs]++; diff[ce + 1]--; }
        cs = s; ce = e;
      }
      if (cs >= 0) { diff[cs]++; diff[ce + 1]--; }
    });
    let cur = 0, mx = 0;
    for (let i = 0; i < n; i++) { cur += diff[i]; if (cur > mx) mx = cur; }
    M.maxLive = mx;
    return M.maxLive;
  }

  function liveBar() {
    let el = document.getElementById("livebar");
    if (!el) {
      if (!document.getElementById("sassFoot") && !document.getElementById("regTop")) return null;
      el = document.createElement("div");
      el.id = "livebar";
    }
    wireBar(el);
    placeBar(el);
    return el;
  }
  function placeBar(el) {
    const top = document.getElementById("regTop"), foot = document.getElementById("sassFoot");
    const host = state.regpos === "top" ? top : foot;
    if (host && el.parentElement !== host) {
      const show = host === foot ? document.getElementById("lvShow") : null;
      if (show && show.parentElement === host) host.insertBefore(el, show);
      else host.appendChild(el);
    }
    if (top) top.hidden = !(state.regpos === "top" && barShown());
  }
  // A fixed height whenever the view is on, so the first hover never shifts rows under the cursor.
  function primeLiveBar() {
    const el = liveBar();
    if (!el) return;
    if (!barShown()) { hideBar(el); return; }
    el.style.display = "";
    placeBar(el);
    syncShowBtn();
    if (!el.innerHTML) {
      el.className = "lv-" + state.regview;
      el.innerHTML = `<span class="lv-title">${state.regview === "used" ? "regs" : "live after"}</span>` +
        `<i class="lv-none">hover a SASS row</i>` + ctlHtml();
      repinChip();
    }
  }
  // A selected chip goes with the view: its highlight would outlive anything that names or undoes it.
  function hideBar(el) {
    el.innerHTML = ""; el.style.display = "none"; placeBar(el); syncShowBtn(); repinChip();
  }

  function repaintLiveBar() {
    // liveBar() creates the bar: without it the first hover inserted it and shifted every pane 26 px (E1-17).
    const el = liveBar();
    if (!el) return;
    if (CUR && lastLiveRow != null) { appendLiveInfo(lastLiveRow); return; }
    const had = barFocus(el);
    el.innerHTML = "";
    primeLiveBar();
    refocusBar(el, had);
  }
  KSettings.on("sass.regView", (v) => { state.regview = v; repaintLiveBar(); });
  KSettings.on("sass.regViewPos", (v) => { state.regpos = v; repaintLiveBar(); });
  KSettings.on("sass.instructionNumbers", () => { if (lastLiveRow != null) repaintLiveBar(); });
  let _rsz = null;
  addEventListener("resize", () => {
    if (state.regview === "used") return;
    clearTimeout(_rsz);
    _rsz = setTimeout(repaintLiveBar, 150);
  });
  let lastLiveRow = null;    // repaint target for a toggle / a resize
  let heldRow = null;        // a row change waiting for keyboard focus to leave the bar

  function usesAt(idx) {
    const { M, flow } = CUR, out = new Map();
    M.rwAt(idx).forEach((mk, rb) => {
      const reg = flow.regs[rb];
      if (reg == null) return;
      const w = mk === 0 || mk === 2, r = mk === 1 || mk === 2;
      out.set(reg, { w, r, last: r && !w && M.diesAt(reg, idx) });
    });
    return out;
  }
  // A register read and written here (`x`) is its own role, ±R3; it never dies here, since the write is a new value.
  function chipHtml(reg, st) {
    const cls = ["lvchip", "lv-" + REG_CLS(reg)];
    const rw = !st.off && !!st.w && !!st.r;
    if (st.off) cls.push("lv-off");
    if (rw) cls.push("lv-rw");
    else {
      if (st.w) cls.push("lv-born");
      if (st.last) cls.push("lv-last");
      else if (st.r) cls.push("lv-rd");
    }
    const why = st.off ? "dead here"
      : rw ? "read and written here"
      : st.w ? "written here"
      : st.last ? "read here for the last time"
      : st.r ? "read here, still live"
      : "live across this instruction";
    const more = st.off ? " (live elsewhere in this function)" : "";
    return `<span class="${cls.join(" ")}" data-reg="${esc(reg)}" tabindex="-1" role="button" ` +
      `aria-label="${esc(reg)}, ${why}" title="${esc(reg)}: ${why}${more}" data-tip="row">` +
      `${rw ? "±" : st.w ? "+" : ""}${esc(reg)}${st.last && !rw ? "×" : ""}</span>`;
  }
  function headHtml(arrI, idx) {
    const addr = hex(CUR.insns[arrI].addr || 0);
    const at = KSettings.get("sass.instructionNumbers") ? "#" + (idx + 1) : "@" + addr;
    return `<span class="lv-title" title="${at === "@" + addr ? "" : "address " + addr + " · "}${LEGEND}" data-tip="help">` +
      `${state.regview === "used" ? "regs" : "live after"} <span class="lv-addr">${at}</span></span> `;
  }
  function ctlHtml() {
    return `<span class="lv-ctl"><span class="lv-modes" role="group" aria-label="Registers the view lists" data-setting="sass.regView">` +
      VIEWS.map((v) => `<button type="button" class="lv-mode" data-view="${v}" aria-pressed="${state.regview === v}" ` +
        `title="${VIEW_TITLE[v]}">${v}</button>`).join("") + `</span>` +
      `<button type="button" class="lvmore lv-hide" id="lvHide" ` +
      `title="Hide the register view; the regs button in the SASS footer brings it back" data-tip="help">hide</button></span>`;
  }
  // The chips are one tab stop (roving tabindex): arrows move, Enter or Space selects, focus previews.
  function wireBar(el) {
    if (el.dataset.lvWired) return;
    el.dataset.lvWired = "1";
    el.addEventListener("click", (e) => {
      const m = e.target.closest(".lv-mode[data-view]");
      if (m) { KSettings.set("sass.regView", m.dataset.view); return; }
      if (e.target.closest("#lvHide")) setFullLiveness(false);
    });
    el.addEventListener("keydown", (e) => {
      const chip = e.target.closest && e.target.closest(".lvchip[data-reg]");
      if (!chip) return;
      const all = [...el.querySelectorAll(".lvchip[data-reg]")], k = all.indexOf(chip);
      const to = e.key === "ArrowRight" || e.key === "ArrowDown" ? all[k + 1]
        : e.key === "ArrowLeft" || e.key === "ArrowUp" ? all[k - 1]
        : e.key === "Home" ? all[0] : e.key === "End" ? all[all.length - 1] : undefined;
      if (to !== undefined) { e.preventDefault(); if (to) focusChip(to); return; }
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault();
      if (Panes.pinnedElement() === chip) Panes.unpin();
      else { const hit = chipHit(chip); if (hit) Panes.pinAnchor(hit); }
    });
    el.addEventListener("focusin", (e) => {
      const chip = e.target.closest && e.target.closest(".lvchip[data-reg]");
      if (!chip) return;
      rovingChips(el, chip);
      if (!pinned() && !quietFocus) paintInterval(chip.dataset.reg);
    });
    el.addEventListener("focusout", (e) => {
      if (el.contains(e.relatedTarget)) return;
      if (!pinned()) clearIntervalPaint();
      // A pin made meanwhile owns the view: a hover from before it must not repaint it.
      if (heldRow != null) setTimeout(() => {
        const r = heldRow;
        heldRow = null;
        if (r != null && CUR && !pinned()) appendLiveInfo(r);
      });
    });
  }
  function focusChip(chip, opt) { rovingChips(chip.closest("#livebar"), chip); chip.focus(opt); }
  function rovingChips(el, want) {
    if (!el) return;
    const all = el.querySelectorAll(".lvchip[data-reg]");
    const pe = window.Panes && Panes.pinnedElement && Panes.pinnedElement();
    const t = want || (pe && el.contains(pe) ? pe : all[0]);
    all.forEach((c) => { c.tabIndex = c === t ? 0 : -1; });
  }
  // Every paint replaces the focused control; put the focus back on its twin, never on a register nobody picked
  // (focus previews). A mouse press's focus goes back too, or it would fall to the page body; only the keys' focus
  // (kb) holds a hover's repaint.
  function barFocus(el) {
    const a = document.activeElement;
    if (!a || !el.contains(a)) return null;
    const kb = a.matches(":focus-visible");
    if (a.matches(".lvchip[data-reg]")) return { reg: a.dataset.reg, kb };
    if (a.matches(".lv-mode[data-view]")) return { sel: `.lv-mode[data-view="${CSS.escape(a.dataset.view)}"]`, kb };
    return { sel: a.id ? "#" + CSS.escape(a.id) : null, kb };
  }
  let quietFocus = false;
  function refocusBar(el, had) {
    if (!had) return;
    const a = document.activeElement;
    if (a && a !== document.body && a.isConnected) return;
    const shown = el.isConnected && el.style.display !== "none";
    const sel = had.reg != null ? `.lvchip[data-reg="${CSS.escape(had.reg)}"]` : had.sel;
    let to = shown && sel ? el.querySelector(sel) : null;
    if (!to && shown) to = el.querySelector('.lv-mode[aria-pressed="true"]');
    if (had.reg != null && !(to && to.matches(".lvchip")) && !pinned()) clearIntervalPaint();
    // The view went away (hide): the focus rests around it, never on the footer's regs button, whose next Enter
    // would bring the view straight back (docs/WEBUI_MAP.md, "The focus rule").
    // A view in the strip under the header hides with its strip, so the focus rests on the footer, as it does when
    // the view sits in the footer.
    const seen = el.isConnected && el.checkVisibility({ visibilityProperty: true });
    if (!to) { window.KFocus?.rest(seen ? el : document.getElementById("sassFoot")); return; }
    // A mouse's focus follows a hover's repaint, which must never scroll the pane to the view.
    const opt = had.kb ? undefined : { preventScroll: true };
    quietFocus = true;
    try { if (to.matches(".lvchip")) focusChip(to, opt); else to.focus(opt); }
    finally { quietFocus = false; }
  }

  // A hover's row change while keyboard focus is in the bar waits until focus leaves: repainting would pull the
  // chips from under the keys.
  function appendLiveInfo(arrI) {
    const el = liveBar();
    if (!el) return;
    const had = barFocus(el);
    if (had?.kb && !pinned() && CUR && lastLiveRow != null && arrI !== lastLiveRow) { heldRow = arrI; return; }
    if (arrI !== lastLiveRow) heldRow = null;   // a repaint of the same row keeps the wait
    paintLiveInfo(el, arrI);
    refocusBar(el, had);
  }
  function paintLiveInfo(el, arrI) {
    lastLiveRow = arrI;
    if (!CUR || !barShown()) { hideBar(el); return; }
    syncShowBtn();
    const { M, insns, flow } = CUR;
    const idx = M.idxOf[arrI];
    if (idx == null) return;
    el.style.display = "";
    placeBar(el);
    if (M.liveDropped) {       // intervals dropped for size — counts stay exact
      el.className = "lv-used";
      el.innerHTML = headHtml(arrI, idx) +
        `<i class="lv-none" title="Over the flow size budget, so the pipeline dropped per-register intervals. The live column is still exact.">` +
        `${(flow.live_counts || [])[idx] != null ? esc((flow.live_counts || [])[idx]) + " registers in use" : ""} — per-register intervals dropped for size</i>` + ctlHtml();
      repinChip();
      return;
    }
    const uses = usesAt(idx), head = headHtml(arrI, idx);
    if (state.regview === "all" && renderAllRegs(el, head, idx, uses)) { repinChip(); return; }
    if (state.regview === "live") { renderLive(el, head, idx, uses); repinChip(); return; }
    const regs = [...uses.keys()].sort((a, b) =>
      (uses.get(b).w - uses.get(a).w) || (regKey(a) - regKey(b)));
    const n = (flow.live_counts || [])[idx];
    el.className = "lv-used";
    // the count before the chips: a footer narrower than the chips scrolls them under its controls, never the count
    el.innerHTML = head +
      (n != null ? `<span class="lv-cnt" title="registers in use at this instruction" data-tip="row">${esc(n)} live</span>` : "") +
      `<span class="lv-chips">` +
      (regs.length ? regs.map((r) => chipHtml(r, uses.get(r))).join("")
                   : "<i class='lv-none'>no register operands</i>") + `</span>` +
      ctlHtml();
    repinChip();
  }

  function renderLive(el, head, idx, uses) {
    const set = CUR.M.liveAfter(idx);
    const uni = regUniverse(CUR.flow);
    const labels = uni && uni.all.length ? uni.all : set.map((x) => x.reg);
    const wideCh = Math.max(3, ...labels.map((r) => r.length)) + 2;
    const cells = Math.max(maxLiveOf(CUR.M, CUR.flow), set.length);
    const boxPx = wideCh * chPx(el) + 8;
    const avail = Math.max(120, el.clientWidth - 16);
    const n = balancedCols(cells, avail, boxPx);
    const chips = set.map((x) => {
      const u = uses.get(x.reg);
      return chipHtml(x.reg, { w: x.born, r: !!(u && u.r), last: x.last && !x.born });
    });
    for (let k = set.length; k < cells; k++) chips.push(`<span class="lvchip lv-pad" aria-hidden="true"></span>`);
    el.className = "lv-live lv-all";
    el.innerHTML = `<div class="lv-allhead">${head}<span class="lv-none">${set.length} live</span>${ctlHtml()}</div>` +
      `<div class="lv-grid" style="grid-template-columns:repeat(${n},${wideCh}ch)">${chips.join("")}</div>`;
  }

  // false when the function has no interval data; the caller falls back to the used list.
  function renderAllRegs(el, head, idx, uses) {
    const uni = regUniverse(CUR.flow);
    if (!uni || !uni.all.length) return false;
    const now = new Map(CUR.M.liveAfter(idx).map((x) => [x.reg, x]));
    // The widest label this function can make, so a register never moves when its status does.
    const wideCh = Math.max(...uni.all.map((r) => r.length)) + 2;
    const boxPx = wideCh * chPx(el) + 12;          // + padding and border
    const avail = Math.max(120, el.clientWidth - 24);
    const rows = [];
    for (const [cls, regs] of [["r", uni.r], ["u", uni.u]]) {
      if (!regs.length) continue;
      const n = balancedCols(regs.length, avail, boxPx);
      rows.push(`<div class="lv-grid lv-grid-${cls}" style="grid-template-columns:repeat(${n},${wideCh}ch)">` +
        regs.map((r) => {
          const x = now.get(r), u = uses.get(r);
          return chipHtml(r, x ? { w: x.born, r: !!(u && u.r), last: x.last && !x.born } : { off: true });
        }).join("") + `</div>`);
    }
    el.className = "lv-all";
    el.innerHTML = `<div class="lv-allhead">${head}${liveCounts(uni, now)}` +
      ctlHtml() + `</div>` + rows.join("");
    return true;
  }
  // Per register class: R, UR and P are three different budgets, so one pooled total says nothing.
  const CLS_LABEL = { r: "R", ur: "UR", p: "P", up: "UP" };
  function liveCounts(uni, now) {
    const tot = {}, on = {};
    uni.all.forEach((r) => {
      const c = REG_CLS(r);
      tot[c] = (tot[c] || 0) + 1;
      if (now.has(r)) on[c] = (on[c] || 0) + 1;
    });
    const parts = ["r", "ur", "p", "up"].filter((c) => tot[c]).map((c) =>
      `<span class="lv-cnt lv-cnt-${c}" title="${on[c] || 0} of the ${tot[c]} ` +
      `${CLS_LABEL[c]} register${tot[c] === 1 ? "" : "s"} this function ever ` +
      `holds live are live at this instruction">${CLS_LABEL[c]} ` +
      `<b>${on[c] || 0}</b>/${tot[c]}</span>`);
    return `<span class="lv-none">${parts.join(" · ")} live here</span>`;
  }

  // Cached against the font size it was measured at.
  let _ch = { fs: "", px: 0 };
  function chPx(el) {
    const fs = getComputedStyle(el).fontSize;
    if (_ch.fs === fs && _ch.px) return _ch.px;
    const probe = document.createElement("span");
    probe.style.cssText = "position:absolute;visibility:hidden;white-space:pre";
    probe.textContent = "0".repeat(20);
    el.appendChild(probe);
    _ch = { fs, px: probe.getBoundingClientRect().width / 20 || 7 };
    probe.remove();
    return _ch.px;
  }
  function clearLiveBar() {
    const el = document.getElementById("livebar");
    heldRow = null;
    if (el) { el.innerHTML = ""; el.style.display = "none"; placeBar(el); repinChip(); }
  }

  const barShown = () => !!CUR && !layers().diff && (state.live === "full" || state.live === "both");
  function setFullLiveness(show) {
    const totals = state.live === "total" || state.live === "both";
    KSettings.set(LAYER_IDS.live, show ? (totals ? "both" : "full") : (totals ? "total" : "none"));
  }

  // The way back to a hidden view: the footer's regs button.
  function syncShowBtn() {
    const b = document.getElementById("lvShow");
    if (!b) return;
    b.hidden = !(CUR && !layers().diff && !barShown());
    if (!b.dataset.lvWired) {
      b.dataset.lvWired = "1";
      b.addEventListener("click", () => {
        setFullLiveness(true);
        // regs goes away as the view comes back: the focus rests on the view, never on its hide, whose next Enter
        // would take it straight away again, and never on the page body (docs/WEBUI_MAP.md, "The focus rule")
        window.KFocus?.rest(document.getElementById("livebar") || b.parentElement);
      });
    }
  }
  KSettings.on(LAYER_IDS.live, () => { syncShowBtn(); repaintLiveBar(); });

  const pinned = () => !!(window.Panes && Panes.pinActive && Panes.pinActive());
  // A chip the new list does not show is released: a highlight nothing on screen names is no selection.
  function repinChip() {
    const bar = document.getElementById("livebar");
    const el = window.Panes && Panes.pinnedElement && Panes.pinnedElement();
    if (el && !el.isConnected && el.classList.contains("lvchip")) {
      const now = bar && bar.querySelector(`.lvchip[data-reg="${CSS.escape(el.dataset.reg || "")}"]`);
      if (!now) Panes.unpin();
      else if (Panes.repaintPin) Panes.repaintPin();
    }
    rovingChips(bar);
  }
  function chipHit(chip) {
    if (!chip || !CUR) return null;
    const reg = chip.dataset.reg;
    const find = () => document.querySelector(`#livebar .lvchip[data-reg="${CSS.escape(reg)}"]`);
    // local: the lifetime lights SASS only, so a maximise of another code view releases it (Panes.pinIsLocal)
    return { el: chip, resolveEl: find, local: true,
             apply: () => { if (window.AppLive && AppLive.clearRegHl) AppLive.clearRegHl(); paintInterval(reg); },
             unmark: clearIntervalPaint };
  }
  if (window.Panes && Panes.registerPinResolver)
    Panes.registerPinResolver((t) => chipHit(t.closest("#livebar .lvchip[data-reg]")));
  // A register's lifetime, pinned from one of its tokens in the listing: its footer chip's interval and roles, on the
  // chip when the footer shows it, else on the token. The footer shows the token's row first, as the ordinary
  // selection did before it (a pin elsewhere had frozen the footer on another row, which may hold no such chip).
  function lifetimeHit(token) {
    const row = token.closest(".row[data-i]");
    if (row && window.AppLive && AppLive.sassRowShown) AppLive.sassRowShown(+row.dataset.i);
    const chip = document.querySelector(`#livebar .lvchip[data-reg="${CSS.escape(token.dataset.reg)}"]`);
    const hit = chipHit(chip || token);
    if (!chip && hit) hit.resolveEl = () => token.isConnected ? token : null;
    return hit;
  }
  // A register token in a SASS instruction cycles through three states. The first click pins the register's lifetime
  // and a second click on the same register its ordinary selection (app_sass.js's pin: its def-use and its rows),
  // the reverse of the older order. A third click clears it, and a click elsewhere starts over. The first click
  // goes on to the page's other click handlers as before, and only its pin is this one's (kscopeOwnClick); the second
  // and third stop here, as before.
  let tokenCycle = null;
  window.addEventListener("blur", () => { tokenCycle = null; });
  document.addEventListener("kscope:pin-changed", () => {
    queueMicrotask(() => { if (!Panes.pinActive()) tokenCycle = null; });
  });
  document.addEventListener("click", (e) => {
    const token = e.target.closest("#sass .reg[data-reg]");
    if (!token || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey ||
        (window.getSelection && !window.getSelection().isCollapsed)) { tokenCycle = null; return; }
    const row = token.closest(".row[data-i]");
    const key = CUR && row ? [CUR.flow, token.dataset.reg] : null;
    const same = key && tokenCycle && key.every((v, i) => v === tokenCycle.key[i]);
    const step = same ? tokenCycle.step + 1 : 1;
    if (step === 1) {
      // With no listing, on the token that holds the pin already, or with this register's lifetime pinned on its
      // footer chip (a chip click or a blur reset the cycle), the page's click-to-pin decides, as before: it lets
      // the token's pin go, or pins the ordinary selection, and the cycle goes on from there.
      const held = Panes.pinnedElement();
      const onChip = !!held && held.matches("#livebar .lvchip") && held.dataset.reg === token.dataset.reg;
      if (!key || held === token || onChip) { tokenCycle = {key, step: onChip ? 2 : 1}; return; }
      tokenCycle = {key, step};
      const hit = lifetimeHit(token);
      if (hit) { e.kscopeOwnClick = true; Panes.pinAnchor(hit); }
      return;
    }
    e.preventDefault(); e.stopImmediatePropagation();
    if (step === 2) {
      const hit = Panes.pinHitAt(token);
      if (hit) { Panes.pinAnchor(hit); tokenCycle = {key, step}; }
      else tokenCycle = null;
    } else { Panes.unpin(); tokenCycle = null; }
  }, true);


  function rowsForRb(M, flow, rb) {
    if (!M._rowsByRb) {
      const map = new Map();
      const rw = flow.rw || [];
      for (let idx = 0; idx < rw.length; idx++) {
        const entries = rw[idx];
        if (!entries) continue;
        for (let j = 0; j < entries.length; j++) {
          const bit = entries[j][0];
          let a = map.get(bit);
          if (!a) map.set(bit, (a = []));
          if (a[a.length - 1] !== idx) a.push(idx);
        }
      }
      M._rowsByRb = map;
    }
    return M._rowsByRb.get(rb) || [];
  }

  function paintInterval(reg) {
    clearIntervalPaint();
    if (!CUR) return;
    const { flow, M } = CUR;
    const ivs = (flow.live || {})[reg] || [];
    const sassEl = document.getElementById("sass");
    const win = sassEl && window.RowWin && RowWin.of ? RowWin.of(sassEl) : null;
    const windowed = !!(win && win.windowed && CUR.itemOf);
    const [lo, hi] = windowed ? win.rendered() : [0, Infinity];
    ivs.forEach(([s, e]) => {
      for (let k = s; k <= e; k++) {
        const arrI = M.arrOf[k];
        if (windowed) {
          const it = CUR.itemOf[arrI];
          if (it < lo || it >= hi) continue;
        }
        liveMarks.add(sassRow(arrI), "lv-mark");
      }
    });
    paintRegRoles(reg);
  }
  function clearIntervalPaint() { liveMarks.clear(); clearRegRoles(); }

  // Every place the function writes, reads and drops a register (sass.liveChipRoles). Its own class names: sharing
  // dfx- would make leaving the bar wipe a row hover's def-use paint.
  function paintRegRoles(reg) {
    if (!CUR || !state.chiproles) return;
    const { flow, M } = CUR;
    const rb = M.regbit[reg];
    if (rb == null) return;
    const words = (s) => (s || "").split(" ").filter(Boolean);
    const idxs = new Set();
    for (const idx of rowsForRb(M, flow, rb)) {
      idxs.add(idx);
      if (idx > 0 && M.rwAt(idx).get(rb) === 0) idxs.add(idx - 1);
    }
    for (const [, e] of ((flow.live || {})[reg] || [])) idxs.add(e);
    for (const idx of idxs) {
      const r = sassRow(M.arrOf[idx]);
      if (!r) continue;
      // The same rule as the bar's × and the row hover (liveAfterOne).
      if (M.diesAt(reg, idx)) roleMarks.add(r, "lvx-last");
      const mk = M.rwAt(idx).get(rb);
      if (mk == null) continue;
      if (mk === 0 || mk === 2) roleMarks.add(r, "lvx-prod");
      if (mk === 1 || mk === 2) roleMarks.add(r, "lvx-cons");
      r.querySelectorAll(".reg[data-reg]").forEach((t) => {
        const wr = t.dataset.writeRegs != null ? words(t.dataset.writeRegs)
          : (t.dataset.reg === reg && t.dataset.role !== "read" ? [reg] : []);
        const rd = t.dataset.readRegs != null ? words(t.dataset.readRegs)
          : (t.dataset.reg === reg && t.dataset.role !== "write" ? [reg] : []);
        if (wr.includes(reg)) roleMarks.add(t, "lvx-def", ...(wr.length > 1 ? ["lvx-wide"] : []));
        else if (rd.includes(reg)) roleMarks.add(t, "lvx-use", ...(rd.length > 1 ? ["lvx-wide"] : []));
      });
    }
  }
  function clearRegRoles() { roleMarks.clear(); }

  document.addEventListener("mouseover", e => {
    if (pinned()) return;
    const chip = e.target.closest("#livebar .lvchip[data-reg]");
    if (chip) { paintInterval(chip.dataset.reg); return; }
    if (!e.target.closest("#livebar")) clearIntervalPaint();
    // A row hover repaints the register view through app.js; a SASS row change clears stale scoreboard marks.
    if (e.target.closest("#sass .row[data-i]")) clearFlowHl();
  });
  const sassPane = document.getElementById("sassPane");
  if (sassPane) sassPane.addEventListener("mouseleave", () => {
    if (pinned()) return;
    clearFlowHl();
  });
  const foot = document.getElementById("sassFoot");
  let fitBar = () => {};
  if (foot && sassPane && window.ResizeObserver) {
    // The register view's title and controls (used | live | all, hide), or the regs button that brings a hidden view
    // back, never leave the footer: a footer too narrow for them beside the provenance column gives them a line of
    // their own (sf-wrap), with the SM pipeline view open or closed (at 140 % text the controls were cut at the
    // footer's right edge beside the open view). Measured from parts whose width does not depend on the wrap, so it
    // never flips back and forth. The view's drawing takes the height the footer's lines leave (sasspipe.js
    // drawingRoom).
    // one ch of the bar's font, measured once per font
    let chKey = "", chPx = 0;
    const chW = (el) => {
      const f = getComputedStyle(el).font;
      if (f !== chKey) {
        const c = document.createElement("canvas").getContext("2d");
        c.font = f; chPx = c.measureText("0").width; chKey = f;
      }
      return chPx;
    };
    fitBar = () => {
      const bar = document.getElementById("livebar"), src = document.getElementById("sassFootSrc");
      const ctl = bar && bar.querySelector(":scope > .lv-ctl"), show = document.getElementById("lvShow");
      let need = null;
      if (bar && bar.parentElement === foot && ctl && !bar.classList.contains("lv-all") && bar.getClientRects().length) {
        const title = bar.querySelector(":scope > .lv-title");
        // the bar's padding and border beside the provenance column, read unwrapped: sf-wrap takes them off, and a
        // need 9 px smaller once wrapped flipped a footer in that band between one line and two on every frame
        const wrapped = foot.classList.contains("sf-wrap");
        if (wrapped) foot.classList.remove("sf-wrap");
        const bs = getComputedStyle(bar), lead = parseFloat(bs.paddingLeft) + parseFloat(bs.borderLeftWidth);
        if (wrapped) foot.classList.add("sf-wrap");
        // the controls sit pinned at the bar's right edge, over chips that scroll under them, so they fit while
        // they clear the title (their own padding keeps the two apart) and leave room for the live count and a few
        // chips (18ch: "4 live +R36 +R37"), which a 473 px pane cut to a sliver under the controls. A fixed room,
        // not the chips' own width, so a hover never moves the footer. A short pane (sasspipe.js sp-short-pane) keeps
        // that line for the listing's rows instead, so its view stays beside the provenance column while its
        // controls fit.
        const chips = sassPane.classList.contains("sp-short-pane") ? 0 : 18 * chW(bar);
        need = (title ? title.offsetWidth : 0) + ctl.offsetWidth + lead + chips;
      } else if (show && show.parentElement === foot && show.getClientRects().length) need = show.offsetWidth;
      let wrap = false;
      if (need != null && src) {
        const fs = getComputedStyle(foot);
        const room = foot.clientWidth - parseFloat(fs.paddingLeft) - parseFloat(fs.paddingRight) - src.offsetWidth -
          (parseFloat(fs.columnGap) || 0);
        wrap = room < need;
      }
      foot.classList.toggle("sf-wrap", wrap);
      // unrounded, so the listing's min-height (sasscols.css) never passes the pane by the rounding
      sassPane.style.setProperty("--sfh", foot.getBoundingClientRect().height + "px");
    };
    const ro = new ResizeObserver(() => fitBar());
    ro.observe(foot);
    const bar = document.getElementById("livebar");
    if (bar) ro.observe(bar);
  }
  // A windowed listing paints fresh rows as it scrolls: repaint the ktime layers over them.
  if (window.RowWin && RowWin.onPaint)
    RowWin.onPaint((host) => {
      if (host && host.id === "sass" && (KTFOCUS.pin || KTFOCUS.hover))
        paintKtimeFocus();
    });

  window.SassFlow = {
    hasFlow, buildIndexMaps, rowHtml, labelText, wireLayers, layers,
    renderList, applyDefUseExact, applyInstructionDeps, appendLiveInfo,
    setKtimeWaits, setKtimeFocus, rowIndexOfAddr, ktimeWaitArray, ktimeFocusPlan,
    ktShareTier,
    mapAddr, remapAddrMap, addrMapOf,
    ktimeEntryOfRow, repaintKtimeFocus: paintKtimeFocus,
    // null for the baseline, the shard's map, or an empty map for a listing that has none.
    ktimeMap: effectiveMap,
    diffRowsBefore,                 // diff-vs-ref: removed reference rows before current row i
    inertAround, hasInert,          // the inert rows a column hangs around row i (the blocks view draws them too)
    active: () => (CUR ? CUR.flow : null),
    current: () => CUR,
    setRenderer: (fn) => { rerender = fn; },
    clearFlowHl,
    // the footer's register view line, again: a short pane (sasspipe.js markShort) keeps no room for its chips
    fitBar: () => fitBar(),
    // `bare` names the flow-less rows the pane shows ("held": the last inline SASS build's rows, kept while a build runs,
    // "noflow": a function with no flow data), or "unpatched" for an inline SASS build that was not patched, whose
    // pane shows a note and no rows; none while the pane shows no rows otherwise.
    bare: () => (CUR ? null : BARE),
    clearCurrent: (bare) => {
      CUR = null; BARE = bare || null; clearLiveBar(); syncShowBtn();
      // Held rows still use their drawn columns. Keep that header and its widths until the replacement paints.
      if (bare !== "held") { unfitColumns(); paintKtimeSchedule(null); }
      if (window.SassCols) SassCols.setPlan(null, null, { keepHeader: bare === "held" });
    },
    _setCurrent: (flow, insns, opts) => {
      if (CUR?.insns !== insns) lastLiveRow = heldRow = null;
      CUR = { flow, insns, M: buildIndexMaps(insns, flow), opts: Object.assign({}, opts, { insns }) };
      applyKtimeWaits(flow, insns);
      if (window.SassDiff) SassDiff.prepare(insns, flow);
      fitColumns(insns, flow);
      if (window.SassCols) {
        const L = layers();
        SassCols.setPlan(colPlan(flow, L, CUR.opts, diffCtx()), { flow, opts: CUR.opts, layers: L });
      }
      repaintLiveBar();
      return CUR;
    },
    _state: state,
  };

  // The blocks view (sassblocks.js) assigns window.SassFlow.renderBlocks; app.js routes to it in blocks view.
})();
