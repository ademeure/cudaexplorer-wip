"use strict";
// The Warp timeline's drawing: the diagram bar and the SVG of every SM group, row,
// band, mark and fold, and the virtual pages a long capture is drawn in.
// ktimeline.js wires one per widget.
const KtCanvas = {
  // Geometry, px: the label column, the axis strip, a row, a band's bar, the unfired
  // tray, a label character (10 px monospace, estimated high) and the gap before the
  // axis's 0, the per-warp wait bar, and the narrowest band that carries its cycles.
  LBL: 122, AX: 16, ROWH: 15, BARH: 9, TRAY: 34, LBL_CH_W: 6.1, LBL_GAP: 12, WBT: 28,
  BAND_LBL_PX: 30,
  // A row with more marks than this is painted by class (rowSvg).
  MERGE_MIN: 256,
  // Past this many rows, virtual pages of 128 (512 dense) exist only near the view.
  VIRTUAL_MIN: 256,
  // The label column: full IDs take what the longest needs, a hang capture its widest
  // hung warp's label, rows labelled "SM n" 48 px more; never so wide that the axis has under 188 px.
  labelWidth(S, smPrefix) {
    return Math.min(Math.max(S.FULLID ? S.LABELWIDTH : KtCanvas.LBL + (smPrefix ? 48 : 0), S.HANGW),
                    Math.max(48, S.DRAW_WIDTH - 188));
  },
  // A stamp's diamond at px on a bar whose top is yb.
  diamondD(px, yb) {
    const h = KtCanvas.BARH / 2 + 1;
    return `M ${px} ${yb - 1} l 4 ${h} l -4 ${h} l -4 ${-h} z`;
  },
  // Spatial hit-test index over warp rows and their bands/stamps/ticks/boxes (O(log N) in row count).
  buildSpatialIndex(groups, frameObj, opts) {
    const M = KtModel;
    const o = opts || {};
    const ax = frameObj.ax, x0 = frameObj.x0, x1 = frameObj.x1, W = frameObj.W;
    const ROWH = KtCanvas.ROWH, BARH = KtCanvas.BARH, AX = KtCanvas.AX;
    const dense = !!o.dense, expanded = o.expanded, hide = o.hide, iter = o.iter;
    const mapX = (c) => M.mapX(ax, c);
    const rowH = (r) => (dense && (!expanded || !expanded.has(r.slot)) ? 1.5 : ROWH);
    const rows = [];
    let y = o.continued ? 0 : AX;
    for (let gi = 0; gi < groups.length; gi++) {
      const g = groups[gi];
      const gOrigin = g.origin || 0;
      for (let ri = 0; ri < g.rows.length; ri++) {
        const r = g.rows[ri];
        const h = rowH(r), y0 = y, y1 = y + h, yb = y0 + 2;
        const shift = gOrigin - (r.shift || 0);
        const isDense = dense && (!expanded || !expanded.has(r.slot));
        const bands = [];
        bands.bar = [yb, yb + BARH];
        if (!isDense && r.marks) {
          for (let mi = 0; mi < r.marks.length; mi++) {
            const mk = r.marks[mi];
            if (!mk.fired || (hide && hide.has(mk.cls))) continue;
            if (iter && M.iterShows && !M.iterShows(mk, iter)) continue;
            const c0 = mk.c0 - shift, c1 = mk.c1 - shift;
            if (!M.inWindow(ax, c0, c1)) continue;
            const bx = mapX(c0);
            if (mk.band) {
              const bw = Math.max(mapX(c1) - bx, 1.5);
              const sp = M.isSpan && M.isSpan(mk.pt);
              bands.push({ pid: mk.pid, it: mk.it || "", x0: bx, x1: bx + bw, c0, c1,
                           block: !!sp, y0: sp ? y0 + 1 : yb, y1: sp ? y0 + h - 1 : yb + BARH,
                           cls: mk.cls });
            } else {
              bands.push({ pid: mk.pid, it: mk.it || "", x0: bx, x1: bx, cls: mk.cls });
            }
          }
        }
        rows.push({ slot: r.slot, row: r, groupIdx: gi, origin: shift, y0, y1, h, dense: isDense, bands });
        y = y1;
      }
    }
    return { rows, height: y, width: W, x0, x1, ax };
  },
  // Binary-search visible row slice [lo, hi) for vertical viewport [vy0, vy1].
  querySpatialY(index, vy0, vy1) {
    const rows = (index && index.rows) || [];
    const n = rows.length;
    if (!n) return [0, 0];
    let lo = 0, hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (rows[mid].y1 <= vy0) lo = mid + 1; else hi = mid;
    }
    const start = lo;
    hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (rows[mid].y0 < vy1) lo = mid + 1; else hi = mid;
    }
    return [start, lo];
  },
  // O(log N) hit-test over a spatial index at canvas coordinates (px, py).
  hitTestSpatial(index, px, py) {
    const rows = (index && index.rows) || [];
    let lo = 0, hi = rows.length - 1, hitRow = null;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const r = rows[mid];
      if (py < r.y0) hi = mid - 1;
      else if (py >= r.y1) lo = mid + 1;
      else { hitRow = r; break; }
    }
    if (!hitRow) return null;
    if (hitRow.dense) return { dense: true, warp: hitRow.slot, row: hitRow.row };
    const M = KtModel, hits = hitRow.bands, bar = hits.bar;
    const blocks = hits.filter((h) => h.block);
    const frame = bar && (py < bar[0] || py > bar[1]) && M.frameAt ? M.frameAt(blocks, px, py) : null;
    const pick = (list) => {
      let best = null, bestD = Infinity;
      for (let i = 0; i < list.length; i++) {
        const h = list[i], d = px < h.x0 ? h.x0 - px : px > h.x1 ? px - h.x1 : 0;
        if (d < bestD && d <= 4) { best = h; bestD = d; }
      }
      return best;
    };
    const b = frame || (M.nearestBand ? M.nearestBand(hits.filter((h) => !h.block), px) : pick(hits.filter((h) => !h.block))) ||
      (M.spanAt ? M.spanAt(blocks, px) : pick(blocks));
    return b ? { pid: b.pid, warp: hitRow.slot, it: b.it || "", mark: b.mark || null, band: b } : null;
  },
  // Batched HTML5 <canvas> 2D track renderer (DPR-scaled, CSS-token colored, zero raw hex).
  paintTrack2D(canvasEl, index, opts) {
    if (!canvasEl || !index || typeof canvasEl.getContext !== "function") return 0;
    const ctx = canvasEl.getContext("2d");
    if (!ctx) return 0;
    const o = opts || {};
    const dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
    const W = Math.max(1, Math.ceil(index.width || 1));
    const H = Math.max(1, Math.ceil(o.viewportHeight || index.height || 1));
    if (canvasEl.width !== Math.round(W * dpr) || canvasEl.height !== Math.round(H * dpr)) {
      canvasEl.width = Math.round(W * dpr);
      canvasEl.height = Math.round(H * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const cs = typeof getComputedStyle === "function" ? getComputedStyle(canvasEl) : null;
    const tok = (name, fallback) => (cs && cs.getPropertyValue(name).trim()) || fallback || "currentColor";
    const muted = tok("--muted"), border = tok("--border"), accent = tok("--accent");
    const clsColors = new Map();
    for (const c of KtModel.LAT_CLASSES.concat(["block", "other"])) {
      clsColors.set(c, tok("--kt-" + c, accent));
    }
    const vy0 = o.scrollTop || 0, vy1 = vy0 + H;
    const [sIdx, eIdx] = KtCanvas.querySpatialY(index, vy0, vy1);
    const M = KtModel, ax = index.ax, x = (c) => M.mapX(ax, c);
    // 1. Vertical grid lines
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const t of M.axisTicks(ax, 84)) {
      const gx = Math.round(t.x) + 0.5;
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, H);
    }
    ctx.stroke();
    // 2. Life lines and batched bands by latency class
    const byCls = new Map();
    ctx.strokeStyle = muted;
    ctx.beginPath();
    for (let i = sIdx; i < eIdx; i++) {
      const item = index.rows[i], r = item.row, ry = item.y0 - vy0;
      if (r.t0 != null && r.t1 != null && r.t1 > r.t0) {
        const lx0 = x(r.t0), lx1 = x(r.t1), ly = ry + item.h / 2;
        ctx.moveTo(lx0, ly);
        ctx.lineTo(lx1, ly);
      }
      for (let bi = 0; bi < item.bands.length; bi++) {
        const b = item.bands[bi];
        const key = b.cls || "other";
        let arr = byCls.get(key);
        if (!arr) byCls.set(key, (arr = []));
        arr.push([b, ry - item.y0]);
      }
    }
    ctx.stroke();
    for (const [cls, list] of byCls) {
      ctx.fillStyle = clsColors.get(cls) || accent;
      ctx.beginPath();
      for (let i = 0; i < list.length; i++) {
        const [b, dy] = list[i];
        if (b.x1 > b.x0) {
          ctx.rect(b.x0, b.y0 + dy, Math.max(1.5, b.x1 - b.x0), Math.max(1.5, b.y1 - b.y0));
        } else {
          const cy = b.y0 + dy + KtCanvas.BARH / 2;
          ctx.moveTo(b.x0, cy - 4);
          ctx.lineTo(b.x0 + 4, cy);
          ctx.lineTo(b.x0, cy + 4);
          ctx.lineTo(b.x0 - 4, cy);
          ctx.closePath();
        }
      }
      ctx.fill();
    }
    return eIdx - sIdx;
  },
};
KtCanvas.create = function (S, { hostEl, IDP, Q, panel, zoom, select, rove, render, modelWith, activity, canCapture }) {
  const M = KtModel;
  const { esc, PINNED, followTips } = KtTips;
  const { AX, BAND_LBL_PX, BARH, LBL_CH_W, LBL_GAP, MERGE_MIN, ROWH, TRAY, VIRTUAL_MIN, WBT,
          labelWidth, diamondD } = KtCanvas;
  const { lifetimeOnly } = Q;
  const { legendHtml, hangWarp } = panel;
  const { winFor } = zoom;
  const { paintPin, repaintRows } = select;
  const { fixRove, focusMemo, focusAgain, focusPending } = rove;
  // One clip id per fold: two SVGs sharing an id clip the second fold against the first's box.
  let FOLDN = 0;
  // The iteration menu, built once per capture: a direct log keeps up to K firings per warp, one option each.
  let ITER_HTML = null;
  let virtualObserver = null;
  // Why a wait control is off for a lifetime capture.
  const NO_WAITS = "Warp lifetimes contain no instruction waits.";

  // The bar over the canvas: the common settings in a row, the rest under "View options".
  // Every control re-renders the capture in hand; none starts a GPU run.
  function canvasBarHtml() {
    if (!S.DATA) return "";
    const life = lifetimeOnly(), hasTb = M.hasTimeBase(S.DATA), view = viewControlsHtml();
    const captured = Array.isArray(S.DATA.warps) ? S.DATA.warps.length : 0, m = S.MODEL;
    // Rule 7: without a global timer the origin is disabled, and says why.
    const originTip = hasTb
      ? "Where each row's 0 is: the warp's own entry, the run's first warp, or the first warp of its "
        + "CTA or SM"
      : "No global timer in this capture. Rows start at warp entry; enable the global timer to compare run, "
        + "CTA or SM origins.";
    const origin = `<label title="${esc(originTip)}"${hasTb ? ' data-tip="help"' : ""}>origin `
      + `<select class="kt-tbase"${hasTb ? "" : " disabled"}>`
      + options(M.TIME_BASES.map((b) => [b, esc(M.TIME_BASE_NAMES[b])]), hasTb ? S.TBASE : "warp")
      + `</select></label>`;
    const rows = `<label class="kt-rowlimit" title="How many warps to draw: ${m.painted} shown`
      + (m.outsideWindow ? `; ${m.outsideWindow} outside zoom` : "")
      + (S.DATA.warps_total > captured ? `; ${S.DATA.warps_total} launched` : "")
      + `. No new GPU run.">warps `
      + `<select class="kt-rows" aria-label="warps to show">`
      + options(M.ROW_CHOICES.map((n) => [n, Number.isFinite(n) ? n : "all"]), S.ROWS)
      + `</select><span class="kt-rowtotal">/ ${captured}</span></label>`;
    // Reset zoom shows only while zoomed: a control for the whole span sits with the span.
    const zoom = S.ZOOM ? button("kt-zreset", "Back to the whole span (0)", "reset zoom") : "";
    const icon = typeof window !== "undefined" && window.KIcons
      ? KIcons.svg(S.FULL ? "fullscreen-exit" : "fullscreen", { size: 12 }) : "";
    const tlTip = S.TLONLY ? "Show the card, chips, warnings, settings and activity graph again (Esc)"
      : "Hide the card, chips, warnings, settings and activity graph; keep the timeline (Esc undoes)";
    const fullTip = S.FULL ? "Back to the pane (Esc)" : "Fill the browser window with the timeline (Esc leaves)";
    // Timeline only hides the pane's capture row, so the bar starts a capture itself (the pane's onCapture).
    const capture = S.TLONLY && canCapture && canCapture() ? button("kt-capture-btn",
      "Capture the warp timeline again with the same settings. Leave Timeline only to change them.", "Capture") : "";
    const screen = button("kt-tlonly-btn", tlTip, "Timeline only", S.TLONLY)
      + button("kt-full-btn", fullTip, icon + (S.FULL ? "exit full window" : "full window"), S.FULL);
    // The tail controls need the global timer's run origin: rows in zoom is off under any other.
    const tail = !S.TAIL ? "" : check("kt-tailrows", S.TAILROWS, "rows in zoom",
      "Hide warps that do not run inside the zoom (origin: run start only)", m.base !== "absolute")
      + button("kt-tail", "Zoom to the last 10% of the kernel on the global time axis, latest first",
               "tail 10%");
    // avg and median are what a SASS cell shows between min and max (docs/SASS_COLUMNS.md);
    // the strip keeps the report's median ranking under both.
    const statTip = life ? NO_WAITS : "Which wait the SASS cells show; max and both also rank the summary.";
    const stat = `<label title="${statTip}"${life ? "" : ' data-tip="help"'}>SASS cells `
      + `<select class="kt-stat"${life ? " disabled" : ""}>${options(M.STATS.map((s) => [s, s]), S.STAT)}`
      + `</select></label>`;
    // View options' summary keeps its place when it opens: its grid takes the next line (kttips.js CSS).
    // In Timeline only the bar is one line: a narrow timeline keeps this first group behind View options
    // (.kt-tlonly in kttips.js), so reset zoom moves beside the pair, where it stays in reach.
    return `<div class="kt-canvasbar" role="group" aria-label="Warp timeline view settings">`
      + `<div class="kt-toolbar-main">${origin}${view.order}${rows}${iterHtml()}${S.TLONLY ? "" : zoom}`
      + `${activity.barButtonHtml()}</div>`
      + `<details class="kt-viewoptions"${S.viewOptionsOpen ? " open" : ""}><summary>View options</summary>`
      + `<div class="kt-optiongrid"><fieldset class="kt-optiongroup"><legend>Rows &amp; display</legend>`
      + view.scope + view.labels + check("kt-dense-toggle", S.DENSE, "ultra dense",
        "1.5 px per warp; click a line to expand it. Color = CTA, gray = exit work", false, true, "ktime.ultraDense") + tail + view.fold
      + `</fieldset><fieldset class="kt-optiongroup"><legend>SASS linking</legend>${stat}${view.highlight}`
      + check("kt-followbox", S.FOLLOW, "follow SASS", life ? NO_WAITS : "Hover a band to scroll to its SASS "
        + "instruction, whatever the SASS pane's jump setting.", life, !life) + (life ? `<span class="kt-optionnote">${NO_WAITS}</span>` : "")
      + `</fieldset><fieldset class="kt-optiongroup"><legend>Export</legend>${view.export}`
      + `<span class="kt-optionnote">Perfetto / Chrome trace · cycle timestamps</span></fieldset>`
      + `</div></details><div class="kt-toolbar-actions">${S.TLONLY ? zoom : ""}${capture}`
      + `<span class="kt-viewpair">${screen}</span></div></div>`;
  }
  // D8 loop boxes, findable: one line just above the warp rows says what this view draws. Boxes drawn:
  // where, with a way to the first; drawn nowhere in this view: why (ultra dense mode, or the one control
  // whose lifting brings a boxed warp back: the zoom's "rows in zoom", the SM filter or warp group, the
  // warps limit), with that way back; a capture with none: why. The boxes are always drawn.
  function loopWhyHtml() {
    const line = (why, text, cls, btn) => `<div class="kt-loopwhy" data-why="${why}"><span>↺ ${esc(text)}</span>`
      + (cls ? `<button type="button" class="kt-zoombtn ${cls}">${btn}</button>` : "") + `</div>`;
    const why = M.loopBoxWhy(S.DATA);
    if (why) return line("none", "No loop box. " + why[0].toUpperCase() + why.slice(1) + ".");
    if (!M.loopBoxStats(S.DATA).length) return "";
    const rows = S.MODEL.groups.flatMap((g) => g.rows).filter((r) => r.loops && r.loops.length);
    const shown = rows.filter((r) => !S.DENSE || S.EXPANDED.has(r.slot));
    if (rows.length && !shown.length)
      return line("hidden", "Ultra dense mode hides the loop boxes; click a warp's line to expand it.",
                  "kt-loopbox-dense", "turn ultra dense off");
    if (!shown.length) {
      const boxed = (over) => modelWith(Object.assign({ fold: false }, over)).groups
        .some((g) => g.rows.some((r) => r.loops && r.loops.length));
      const way = [[S.TAILROWS && S.ZOOM, { window: null }, "the zoom's rows in zoom leaves", "kt-loopbox-zoom", "reset zoom"],
                   [(S.SM && S.SM !== "all") || S.GROUP !== "all", { sm: "all", group: "all" },
                    "the SM filter or warp group leaves", "kt-loopbox-all", "show every SM"],
                   [Number.isFinite(S.ROWS), { rows: Infinity }, "the warps limit leaves", "kt-loopbox-rows", "show every warp"]]
        .find(([on, over]) => on && boxed(over));
      if (way) return line("hidden", `No drawn warp has a loop box: ${way[2]} out every warp with one.`, way[3], way[4]);
      return boxed({ window: null, sm: "all", group: "all", rows: Infinity })
        ? line("hidden", "No drawn warp has a loop box: together the zoom, the SM filter and the warps limit leave "
          + "out every warp with one.", "kt-loopbox-every", "show every warp")
        : line("hidden", "No drawn warp has a loop box in this view.");
    }
    // past two loops the line names the longest, and the card's table lists the rest
    const all = M.loopBoxStatsOf(shown);
    const stats = all.length > 2 ? [all.reduce((a, b) => (b.cy > a.cy ? b : a))] : all;
    const one = (st) => "Loop " + (st.header_row != null ? M.rowRef(st.header_row) : st.header_pc || "?")
      + ": the first " + M.fmtCy(st.n - 1) + " of " + M.fmtCy(st.n) + " iterations took " + M.fmtCy(st.cy)
      + " cy" + (shown.length > 1 ? " (median)" : "") + ".";
    return line("drawn", `Blue loop box${shown.length > 1 ? "es" : ""} on ${M.plural(shown.length, "warp")}`
      + (all.length > 2 ? `, for ${all.length} loops. The longest: ` : ". ") + stats.map(one).join(" ") + " Hover one to light its last iteration.", "kt-loopbox-go", "go to the first box");
  }
  // Rule 5: the iteration control exists only when there is a choice.
  function iterHtml() {
    const opts = M.iterOptions(S.DATA);
    if (!opts.length) return "";
    if (!ITER_HTML || ITER_HTML.opts !== opts)
      ITER_HTML = { opts, parts: opts.map((o) => [`<option value="${esc(o.value)}"`,
                                                  `>${esc(o.label)}</option>`]) };
    const retention = M.ringRetention(S.DATA);
    return `<label>iteration <select class="kt-iter">`
      + ITER_HTML.parts.map(([a, b], i) => a + (S.ITER === opts[i].value ? " selected" : "") + b).join("")
      + `</select></label>`
      + (retention ? `<span class="kt-lg" title="A batch holds up to 32 bytes of stamps plus a point tag; `
        + `batches are not loop iterations" data-tip="help">${esc(retention)}</span>` : "");
  }
  // The bar's pieces: a labelled checkbox (off for a lifetime capture, with the reason as
  // its tip), a button, and a menu's options [value, label, extra attributes].
  // setting: the KSettings row it holds (data-setting), which the Settings dialog finds it by
  function check(cls, on, text, tip, disabled = false, help = true, setting = "") {
    return `<label title="${esc(tip)}"${help ? ' data-tip="help"' : ""}><input type="checkbox" class="${cls}"`
      + `${setting ? ` data-setting="${setting}"` : ""}${on ? " checked" : ""}${disabled ? " disabled" : ""}>${text}</label>`;
  }
  const button = (cls, tip, html, pressed) => `<button type="button" class="kt-zoombtn ${cls}"`
    + `${pressed == null ? "" : ` aria-pressed="${pressed ? "true" : "false"}"`} title="${tip}" `
    + `data-tip="help">${html}</button>`;
  const options = (list, chosen) => list.map(([v, label, extra = ""]) =>
    `<option value="${v}"${v === chosen ? " selected" : ""}${extra}>${label}</option>`).join("");
  function canvasHtml() {
    S.HITS = new Map();
    S.VIRTUAL = [];
    if (!S.MODEL.groups.length || !S.MODEL.points.length)
      return `<div class="kt-empty">this artifact has no warp slots to draw`
        + ` — the plan captured ${M.plural(S.MODEL.points.length, "point")}.</div>` + legendHtml();
    let h = loopWhyHtml();
    FOLDN = 0;
    S.LOOPTIER = loopTier();
    // Single-warp SM groups share one SVG, each row keeping its own origin. Every SVG draws with the one
    // map (S.FRAME), so only the first carries the axis strip: the next would repeat it.
    const { multi, compact } = M.splitAxes(S.MODEL.groups);
    const virtual = S.MODEL.painted > VIRTUAL_MIN && typeof IntersectionObserver === "function";
    multi.forEach((g, groupIndex) => {
      g.continued = groupIndex > 0;
      // The marks lane rides the first axis. Past VIRTUAL_MIN only pages near the view exist.
      if (!virtual) { h += groupHtml(g, groupIndex === 0); return; }
      // Fixed-height pages keep the scroll range real, while only nearby
      // SVGs exist. No giant SVG, and no discarded rows at the tail.
      h += groupHeaderHtml(g) + (groupIndex === 0 ? flagLane() : "");
      const pageSize = S.DENSE ? 512 : 128;
      for (let i = 0; i < g.rows.length; i += pageSize) {
        const rows = g.rows.slice(i, i + pageSize);
        const page = { ...g, virtual: true, continued: g.continued || i > 0, rows };
        const id = S.VIRTUAL.push(page) - 1;
        h += `<div class="kt-vpage" data-vpage="${id}" `
          + `style="height:${(page.continued ? 0 : AX) + rowsHeight(page.rows)}px"></div>`;
      }
    });
    if (compact.length) h += compactHtml(compact);
    return h + legendHtml();
  }
  // The one cycle -> px map every axis of the view draws with, kept as S.FRAME for the draw (ktimeline.js
  // layout): the drawing width, the x range left of the wait bar and tray, and the map over the model's one
  // span and fold plan, zoom included. One label column serves every axis, as wide as the widest needs (the
  // "SM n" prefix of the compact axis and the ignore-SM orders), so one cycle is one x on every SM.
  function frame() {
    const m = S.MODEL, W = S.DRAW_WIDTH, x1 = W - 8 - TRAY - S.WBAR;
    const x0 = labelWidth(S, m.groups.some((g) => g.ungrouped) || M.splitAxes(m.groups).compact.length > 0);
    return { W, x0, x1, ax: M.axis(m.span, x0, x1, m.foldPlan, winFor(m.span)) };
  }
  // One axis's SVG: grid and folds, the axis words on its first page, the tray rule, and
  // `lines` [{r, g, prefix}] (the compact axis's rows each keep their own group's origin).
  function axisSvg(attrs, continued, lines, pad) {
    const { W, x0, x1, ax } = S.FRAME, xt = x1 + S.WBAR, x = (c) => M.mapX(ax, c);
    const H = (continued ? 0 : AX) + lines.reduce((n, l) => n + rowHeight(l.r), 0) + pad;
    let s = `<svg class="kt-svg" width="${W}" height="${H}" role="img" ${attrs}`
      + `data-span="${S.MODEL.span}" data-x0="${x0}" data-x1="${x1}">`
      + gridSvg(ax, H, x1, continued)
      + (continued ? "" : `<text class="kt-ax" x="${x0 - 6}" y="${AX - 5}" text-anchor="end">`
        + `${esc(axisUnit())} →</text>`
        + (lifetimeOnly() ? "" : `<text class="kt-ax" x="${x1 + 6}" y="${AX - 5}">wait</text>`))
      + `<line class="kt-trayrule" x1="${xt + 5}" y1="${continued ? 0 : AX - 3}" x2="${xt + 5}" y2="${H}"/>`
      + (continued ? "" : `<text class="kt-ax" x="${xt + 9}" y="${AX - 5}">∅</text>`);
    let y = continued ? 0 : AX;
    lines.forEach(({ r, g, prefix }) => {
      s += rowSvg(r, g, x, W, x1, prefix, ax, y);
      y += rowHeight(r);
    });
    return s + `</svg>`;
  }
  // The single-warp SMs' one SVG. After a multi-warp group it continues that group's axis; alone it carries the
  // axis strip and the marks lane.
  function compactHtml(groups) {
    const continued = S.MODEL.groups.length > groups.length, b = S.MODEL.base;
    return `<div class="kt-gh"><b>${M.plural(groups.length, "SM")}</b>` + (b === "warp"
      ? `<span title="Each row starts at its own entry: lengths compare across rows, positions do not" `
        + `data-tip="help">1 warp each · shared axis, each row from its own entry</span>`
      : `<span title="Rows are shifted by their global-timer entry, so positions compare across rows" `
        + `data-tip="help">1 warp each · ${esc(M.TIME_BASE_TEXT[b])}</span>`) + `</div>`
      + (continued ? "" : flagLane()) + compactSvg(groups);
  }
  function compactSvg(groups) {
    return axisSvg("", S.MODEL.groups.length > groups.length, groups.map((g) =>
      ({ r: g.rows[0], g, prefix: "SM" + (g.smid == null ? "?" : g.smid) + " " })), 4);
  }
  function groupSvg(g) {
    return axisSvg(`data-sm="${g.smid == null ? "" : g.smid}" `, g.continued,
      g.rows.map((r) => ({ r, g, prefix: g.ungrouped ? "SM" + (r.smid ?? "?") + " " : null })),
      g.virtual ? 0 : 4);
  }
  function groupHtml(g, lane) {
    return (g.virtual ? "" : groupHeaderHtml(g)) + (lane ? flagLane() : "") + groupSvg(g);
  }
  function groupHeaderHtml(g) {
    const name = !g.ungrouped ? "SM " + (g.smid == null ? "?" : g.smid)
      : (S.MODEL.order === "start-global" ? "start order" : "warp order") + " · SM ignored";
    return `<div class="kt-gh"><b>${name}</b>${baseHtml(g)}<span>${g.rows.length}`
      + `${g.rows.length < g.total ? " of " + g.total : ""} warp${g.total === 1 ? "" : "s"}</span></div>`;
  }
  // Rule 7: plain cycles under `warp`, cycles at the measured clock under the other bases.
  function axisUnit() {
    const ghz = M.clockGhz(S.DATA);
    return S.MODEL.base === "warp" || ghz == null ? "cycles" : "cy @ " + ghz.toFixed(2) + " GHz";
  }
  function baseHtml(g) {
    const b = S.MODEL.base, span = `span ${M.fmtCy(g.span)} cy`;
    if (b === "warp" && g.ungrouped) return `<span>0 = each warp's entry · ${span}</span>`;
    if (b === "warp")
      return `<span title="Origin = this group's earliest stamp; each SM has its own clock" data-tip="help">`
        + `origin ${M.fmtCy(g.origin)} · ${span}</span>`;
    const org = M.timeOrigins(S.DATA);
    const at = org && b === "sm" && g.smid != null && org.sm.has(g.smid)
      ? " at " + Math.round((org.sm.get(g.smid) - org.abs) * org.ghz) + " cy after the first warp" : "";
    return `<span title="time base ${esc(b)}: cycles at ${esc(M.clockText(S.DATA) || "the run's clock")}; `
      + `positions compare between rows${b === "absolute" ? " and between SM groups" : ""}">`
      + `${b === "absolute" ? "" : esc(M.TIME_BASE_TEXT[b]) + esc(at) + " · "}${span}</span>`;
  }
  // The marks lane (D2.4), over the first axis: a flag at each mark's median arrival over every drawn warp, each
  // warp's stamps taken from its own origin, so the flag stands where the one map draws that offset on every SM.
  const FLAGH = 17, FLAG_GAP = 12;
  function flagLane() {
    const { ax, x0, W } = S.FRAME;
    if (S.HIDE.has("mark")) return "";
    const by = new Map();
    S.MODEL.groups.forEach((g) => g.rows.forEach((r) => (r.ticks || []).forEach((t) => {
      if (!t.fired) return;
      if (!by.has(t.name)) by.set(t.name, { name: t.name, pid: t.pid, xs: [] });
      by.get(t.name).xs.push(t.c0 - (g.origin - (r.shift || 0)));
    })));
    const flags = [...by.values()].map((f) => Object.assign(f, { c: M.median(f.xs) }))
      .filter((f) => f.c != null && M.inWindow(ax, f.c, f.c))
      .map((f) => Object.assign(f, { px: M.mapX(ax, f.c) }))
      .sort((a, b) => a.px - b.px || (a.name < b.name ? -1 : 1));
    if (!flags.length) return "";
    let s = `<svg class="kt-flags" width="${W}" height="${FLAGH}" role="group" `
      + `aria-label="Marks: each at its median arrival over the warps below">`
      + `<text class="kt-ax" x="${x0 - 6}" y="${FLAGH - 5}" text-anchor="end">marks</text>`;
    // Flags closer than a flag's own width share one label, named after the last
    // flag ("loads · stores"), each name its own hit.
    const CW = LBL_CH + 1, SEP = " · ", runs = [];
    flags.forEach((f) => {
      const run = runs[runs.length - 1];
      if (run && f.px - run[run.length - 1].px < FLAG_GAP) run.push(f); else runs.push([f]);
    });
    runs.forEach((run, ri) => {
      const next = runs[ri + 1], last = run[run.length - 1];
      const fit = Math.floor(((next ? next[0].px : W - 4) - last.px - 12) / CW);
      const cut = (name, n) => (n >= name.length ? name : n >= 3 ? name.slice(0, n - 1) + /* not a wait: an abbreviated value or static text. */ "…" : "");
      const whole = run.reduce((n, f) => n + f.name.length, 0) + SEP.length * (run.length - 1);
      const share = Math.floor((fit - SEP.length * (run.length - 1)) / run.length);
      const names = run.map((f) => (run.length === 1 ? cut(f.name, fit)
        : whole <= fit ? f.name : cut(f.name, share)));
      const shared = run.length > 1 && names.every(Boolean);
      let tx = last.px + 9;
      run.forEach((f, i) => {
        const nm = run.length > 1 && !shared ? "" : names[i];
        const pin = S.PIN && S.PIN.mark === f.name ? " kt-pinned" : "";
        const tip = "⚑ " + f.name + ": median " + M.fmtCy(f.c) + " cy on this axis, over "
          + f.xs.length + " warp" + (f.xs.length === 1 ? "" : "s") + " · click pins it";
        const x = shared ? tx : f.px + 9;
        const hit = shared
          ? `<rect class="kt-flagglyph" x="${f.px - 2}" y="0" width="8" height="${FLAGH}"/>`
            + `<rect class="kt-flaghit" x="${x - 1}" y="0" width="${nm.length * CW + 2}" height="${FLAGH}"/>`
          : `<rect class="kt-flaghit" x="${f.px - 4}" y="0" width="${Math.max(14, 12 + nm.length * CW)}" `
            + `height="${FLAGH}"/>`;
        s += `<g class="kt-flag${pin}${S.MARKLIT === f.name ? " kt-mlit" : ""}" data-flag="${esc(f.name)}" `
          + `data-pid="${esc(f.pid)}" tabindex="0" role="button" aria-label="${esc(tip)}">`
          + hit
          + `<line x1="${f.px}" y1="2" x2="${f.px}" y2="${FLAGH}"/>`
          + `<path d="M ${f.px} 2 h 7 l -2.2 3 l 2.2 3 h -7 z"/>`
          + (nm ? `<text x="${x}" y="${FLAGH - 7}">${esc(nm)}</text>` : "")
          + `</g>`;
        if (shared && i < run.length - 1)
          s += `<text class="kt-flagsep" x="${tx + (nm.length + SEP.length / 2) * CW}" `
            + `y="${FLAGH - 7}" text-anchor="middle">·</text>`;
        tx += (nm.length + SEP.length) * CW;
      });
    });
    return s + `</svg>`;
  }
  // The cycle map and origin a warp's row is drawn with, zoom window included; null for no such row.
  function rowFrame(slot) {
    for (const g of S.MODEL.groups) {
      const r = g.rows.find((q) => q.slot === slot);
      if (r) return { ax: S.FRAME.ax, o: g.origin - (r.shift || 0) };
    }
    return null;
  }
  function rowHeight(r) { return S.DENSE && !S.EXPANDED.has(r.slot) ? 1.5 : ROWH; }
  function rowsHeight(rows) { return rows.reduce((n, r) => n + rowHeight(r), 0); }
  function fullWarpLabel(r) {
    const start = M.absCycles(S.DATA, r.warp, r.lo, S.MODEL.origins);
    const duration = r.total == null ? null : Math.round(r.total);
    return `SM${r.smid ?? "?"} g${r.warp.cta ?? "?"}w${r.warp.warp_in_cta ?? "?"} [${start ?? "?"}+`
      + `${duration ?? "?"}=${start == null || duration == null ? "?" : start + duration}]`;
  }
  // The grid, the axis words and the folds. A fold's label is centred on its break and wins the axis line
  // there: a tick label it would overlap (by the 9 px text's LBL_CH estimate, 4 px apart) is left out.
  function gridSvg(ax, H, x1, continued = false) {
    const top = continued ? 0 : AX;
    const folds = ((ax && ax.segs) || []).filter((g) => g.fold).map((g) => {
      const label = continued ? "" : M.foldLabel(g, S.DATA), mid = (g.x0 + g.x1) / 2;
      return { g, label, lo: mid - label.length * LBL_CH / 2 - 4, hi: mid + label.length * LBL_CH / 2 + 4 };
    });
    let s = "";
    M.axisTicks(ax, 84).forEach((t) => {
      s += `<line class="kt-grid" x1="${t.x}" y1="${Math.max(0, top - 3)}" x2="${t.x}" `
        + `y2="${H}"/>`;
      const text = M.fmtCy(t.c), tx = t.x + 3;
      if (!continued && t.x < x1 - 26 && !folds.some((f) => tx < f.hi && tx + text.length * LBL_CH > f.lo))
        s += `<text class="kt-ax" x="${tx}" y="${AX - 5}">${esc(text)}</text>`;
    });
    const mode = (S.MODEL.folds || {}).mode || null;
    folds.forEach(({ g, label }) => {
      const w = g.x1 - g.x0, y = Math.max(0, top - 3), h = H - y;
      // A title attribute, not an SVG <title>: the tooltip layer reads attributes.
      s += `<g class="kt-fold" title="${esc(M.foldTip(g, mode, S.DATA))}">`
        + `<rect class="kt-foldbg" x="${g.x0}" y="${y}" width="${w}" `
        + `height="${h}"/>` + hatchSvg("kt-foldhatch", g.x0, y, w, h, 7)
        + (continued ? "" : `<text class="kt-foldlbl" x="${g.x0 + w / 2}" y="${AX - 5}" `
        + `text-anchor="middle">${esc(label)}</text>`)
        + (h > 190
          ? `<text class="kt-foldnote" text-anchor="middle" `
            + `transform="rotate(-90 ${g.x0 + w / 2} ${y + h / 2})" `
            + `x="${g.x0 + w / 2}" y="${y + h / 2 + 3}">`
            + `${esc(M.foldNote(mode))}</text>` : "")
        + `</g>`;
    });
    return s;
  }
  // An ultra-dense row: one 1.5 px line per warp, coloured by CTA; a click expands it.
  function denseRowSvg(r, g, x, W, x1, ax, y) {
    const mid = y + 0.75, o = g.origin - (r.shift || 0), x0 = ax.x0;
    const line = (a, b, cls) => (a == null || b == null || !M.inWindow(ax, a, b) ? ""
      : `<line class="${cls}" x1="${Math.max(x0, x(a))}" x2="${Math.min(x1, Math.max(x(a) + 0.5, x(b)))}" `
        + `y1="${mid}" y2="${mid}"/>`);
    let s = `<g class="kt-dense-row" style="--kt-cta:${S.CTA_COLORS.get(r.slot) || "var(--muted)"}" `
      + `data-dense-warp="${r.slot}" data-warp="${r.slot}" tabindex="${S.ROVE === "d" + r.slot ? 0 : -1}" `
      + `role="button" aria-label="Expand warp ${r.slot}" data-tip="row" title="${esc(fullWarpLabel(r))} · click to expand">`
      + `<rect class="kt-dense-hit" x="0" y="${y}" width="${W}" height="1.5"/>`
      + line(r.t0, r.t1, "kt-dense-life");
    // No loop box here: its line would cover the row's CTA colour.
    if (r.xb) s += line(r.xb.c0 - o, r.xb.c1 - o, "kt-dense-exit");
    M.paintOrder(r.marks).forEach((mk) => {
      if (!S.HIDE.has(mk.cls) && mk.fired && mk.band && M.iterShows(mk, S.ITER))
        s += line(mk.c0 - o, mk.c1 - o, "kt-c-" + mk.cls);
    });
    if (!S.HIDE.has("mark"))
      M.shownTicks(r).forEach((t) => {
        const c = t.c0 - o;
        if (t.fired && M.inWindow(ax, c, c))
          s += `<line class="kt-dense-tick" data-mark="${esc(t.name)}" x1="${x(c)}" x2="${x(c)}" `
            + `y1="${y}" y2="${y + 1.5}"/>`;
      });
    return s + `</g>`;
  }
  function spanShort(pt) {
    if (M.isBlock(pt)) return String((pt.sass_block || {}).label || "block");
    return String(pt.label || pt.kind || "span");
  }
  // Band labels placed so none covers another: wait counts first, then spans
  // inner to outer. A label that fits nowhere is left to the hover.
  const LBL_CH = 5;
  function bandLabels(labels, yb) {
    const taken = [];
    const free = (a, b) => taken.every(([c, d]) => b + 3 <= c || a >= d + 3);
    let s = "";
    labels.slice().sort((a, b) => (a.span - b.span) || (a.bw - b.bw)).forEach((l) => {
      const tries = [];
      [l.text, l.count].forEach((t, k) => {
        if (k === 1 && t === l.text) return;
        const tw = t.length * LBL_CH;
        if (tw + 4 > l.bw) return;
        const mid = { t, a: l.bx + l.bw / 2 - tw / 2, x: l.bx + l.bw / 2, anchor: "middle" };
        const start = { t, a: l.bx + 3, x: l.bx + 3, anchor: "start" };
        const end = { t, a: l.bx + l.bw - 3 - tw, x: l.bx + l.bw - 3, anchor: "end" };
        tries.push(...(!l.span ? [mid] : l.bracket ? [start, mid, end] : [mid, start, end]));
      });
      const hit = tries.find((c) => free(c.a, c.a + c.t.length * LBL_CH));
      if (!hit) return;
      taken.push([hit.a, hit.a + hit.t.length * LBL_CH]);
      s += `<text class="kt-bandlbl${l.span && hit.t !== l.count ? " kt-spanlbl" : ""}" `
        + `x="${hit.x}" y="${yb + BARH - 1.5}" text-anchor="${hit.anchor}">${esc(hit.t)}</text>`;
    });
    return s;
  }
  function rowLabel(r, lblPrefix) {
    const grp = M.warpGroup(r.warp);
    const lbl = S.FULLID ? fullWarpLabel(r) : (lblPrefix || "") + "w" + r.slot
      + (grp ? " " + (grp === "both" ? "early+late" : grp) : "")
      + (r.total != null ? "  " + M.fmtCy(r.total) + "cy" : "");
    // Rule 7: an unplaced warp says so; a silent shift of 0 would read as "it started first".
    const unp = r.unplaced ? " · no time" : "";
    const hw = hangWarp(r.slot);
    const gone = hw && hw.lanes && hw.lanes.left
      && (hw.hang_state === "stuck" || hw.hang_state === "progressing")
      ? ` \u00B7 ${hw.lanes.left}/${hw.lanes.launched} left` : "";
    const hw0 = M.hangLabel(hw, S.DATA);
    const hang = hw0 ? "  " + hw0 + gone : "";
    const hnote = hang && hw.waiting_in && hw.waiting_in.note ? String(hw.waiting_in.note) : "";
    return { text: lbl + unp + hang, hang: !!hang, hnote };
  }
  // A hang capture's label column is as wide as its widest hung-warp label, up to
  // labelWidth's cap; past it rowSvg cuts.
  function hangLabelWidth() {
    if (!S.DATA || S.DATA.capture_mode !== "hang" || !S.MODEL) return 0;
    const { compact } = M.splitAxes(S.MODEL.groups);
    const one = new Set(compact);
    let need = 0;
    S.MODEL.groups.forEach((g) => g.rows.forEach((r) => {
      const pre = one.has(g) ? "SM" + (g.smid == null ? "?" : g.smid) + " "
        : g.ungrouped ? "SM" + (r.smid ?? "?") + " " : null;
      const L = rowLabel(r, pre);
      if (L.hang) need = Math.max(need, 4 + L.text.length * LBL_CH_W + LBL_GAP);
    }));
    return Math.ceil(need);
  }
  function setOf(sets, cc) {
    let v = sets.get(cc);
    if (!v) sets.set(cc, (v = { b: "", p: "" }));
    return v;
  }
  // One warp's row: the life line, the wait bar, the exit block, the marks (spans at
  // the back, waits over them, stamps on top), their labels, the ticks of D2.4 marks,
  // the unfired tray, and the label that focuses the warp.
  function rowSvg(r, g, x, W, x1, lblPrefix, ax, y) {
    if (S.DENSE && !S.EXPANDED.has(r.slot)) return denseRowSvg(r, g, x, W, x1, ax, y);
    const yb = y + 2;
    // Rule 7: the row's origin is the group's less its time-base shift.
    const o = g.origin - (r.shift || 0);
    // Hit geometry, not transparent rects: fixed rects in point order let a later
    // point cover an earlier band. M.nearestBand answers per pointer move.
    const bands = [];
    bands.bar = [yb, yb + BARH];
    S.HITS.set(r.slot, bands);
    const foc = S.FOCUS === r.slot ? " kt-focus" : "";
    // A row of many marks is painted as one path per colour class, not a node per
    // mark. Hits stay in HITS; pins and lights are drawn over it (KtSelect markOverlays).
    const sets = r.marks.length > MERGE_MIN ? new Map() : null;
    const cta = S.DENSE ? ` style="--kt-cta:${S.CTA_COLORS.get(r.slot) || "var(--muted)"}"` : "";
    let s = `<g class="kt-wrow${foc}"${cta} data-warp="${r.slot}"${sets ? ' data-merged="1"' : ""}>`
      + `<rect class="kt-rowbg${foc}" x="0" y="${y}" width="${W}" height="${ROWH}"/>`;
    if (r.t0 != null && r.t1 != null && r.t1 > r.t0)
      s += `<line class="kt-life${r.unplaced ? " kt-unplaced" : ""}" x1="${x(r.t0)}" y1="${y + ROWH / 2}" `
        + `x2="${x(r.t1)}" y2="${y + ROWH / 2}"/>`;
    const xt = x1 + S.WBAR;
    s += waitBarSvg(r, x1, y, yb) + exitBlockSvg(r, o, ax, x, y) + loopBoxSvg(r, o, ax, x, y);
    const mk = marksSvg(r, ax, x, o, y, yb, xt, bands, sets);
    s += mk.svg + bandLabels(mk.labels, yb) + ticksSvg(r, ax, x, o, y, bands);
    if (mk.unf > TRAY_MAX)
      s += `<text class="kt-ax" x="${xt + 12 + TRAY_MAX * 8}" y="${yb + BARH}" `
        + `title="${mk.unf} points never fired in this warp; the tray shows the first ${TRAY_MAX}">`
        + `+${mk.unf - TRAY_MAX}</text>`;
    s += rowLabelSvg(r, lblPrefix, ax, yb, foc);
    if (S.DENSE)
      s += `<text class="kt-dense-collapse" data-dense-collapse="${r.slot}" x="${W - 12}" y="${y + 11}" `
        + `tabindex="${S.ROVE === "c" + r.slot ? 0 : -1}" role="button" aria-label="Collapse warp ${r.slot}" `
        + `title="collapse this warp">−</text>`;
    return s + `</g>`;
  }
  // A fixed-width tray holds a fixed number of unfired markers; the rest become a count.
  const TRAY_MAX = 3;
  // The warp's wait total (home marks only) against its life, entry to exit.
  function waitBarSvg(r, x1, y, yb) {
    if (lifetimeOnly() || !(r.total != null && r.total > 0 && r.waitTotal != null)) return "";
    const f = Math.max(0, Math.min(1, r.waitTotal / r.total));
    const hot = f > 0.5 ? " kt-wbhot" : "";
    const th = 6, ty = y + (ROWH - th) / 2, tx = x1 + 6;
    const pct = f >= 0.995 ? "100%" : (f * 100).toFixed(f < 0.1 ? 1 : 0) + "%";
    return `<g class="kt-wb" data-wb="1" data-warp="${r.slot}" data-tip="row" title="`
      + `${esc("warp " + r.slot + " waited " + M.fmtCy(r.waitTotal) + " of its "
            + M.fmtCy(r.total) + " cy (" + pct + "): every measured wait, one "
            + "firing per point, over its entry-to-exit life")}">`
      + `<rect class="kt-wbtrack" x="${tx}" y="${ty}" width="${WBT}" height="${th}" rx="1"/>`
      + `<rect class="kt-wbfill${hot}" x="${tx}" y="${ty}" width="${(WBT * f).toFixed(1)}" `
      + `height="${th}" rx="1"/>`
      + `<text class="kt-wbtxt${hot}" x="${tx + WBT + 3}" y="${yb + BARH - 1}">${pct}</text></g>`;
  }
  // Rule 6: the exit store block, hatched at the row's end.
  function exitBlockSvg(r, o, ax, x, y) {
    if (!r.xb) return "";
    const c0 = r.xb.c0 - o, c1 = r.xb.c1 - o;
    if (!M.inWindow(ax, c0, c1)) return "";
    const bx = x(c0), bw = Math.max(x(c1) - bx, 1.5);
    return `<g class="kt-xb" data-xb="1" data-warp="${r.slot}">`
      + `<rect class="kt-xbbg" x="${bx}" y="${y + 1}" width="${bw}" `
      + `height="${ROWH - 2}" rx="1"/>` + hatchSvg("kt-xbhatch", bx, y + 1, bw, ROWH - 2, 5) + `</g>`;
  }
  // Diagonals in a clip box (a fold, the exit block, a loop box's folded part): a shared <pattern>
  // needs one id per document, and there can be 60 axes.
  function hatchSvg(cls, hx, hy, hw, hh, step) {
    const id = "kthatch" + IDP + (FOLDN++);
    let s = "";
    for (let i = -hh; i < hw; i += step)
      s += `<line class="${cls}" x1="${hx + i}" y1="${hy + hh}" x2="${hx + i + hh}" y2="${hy}"/>`;
    return `<clipPath id="${id}"><rect x="${hx}" y="${hy}" width="${hw}" height="${hh}"/></clipPath>`
      + `<g clip-path="url(#${id})">${s}</g>`;
  }
  // D8 loop boxes (loops: last): from the clock just before the warp's last entry into a loop
  // to that loop's first last-iteration stamp, i.e. the N-1 iterations before the last one. An
  // opaque blue behind the marks, so the life line, the grid and the row's hover tint stay out of
  // it; where a gap fold runs through it, the fold's hatch shows inside. Outer boxes first, and a
  // box inside another (nested loops) is inset so both outlines read. The label's form is the
  // timeline's (S.LOOPTIER, loopTier), and it goes when that form does not fit. The hover's bracket
  // over the last iteration is drawn hidden (CSS shows it).
  function loopBoxSvg(r, o, ax, x, y) {
    if (!S.MODEL.loopBox || !r.loops || !r.loops.length) return "";
    const ghz = M.clockGhz(S.DATA);
    const boxes = r.loops.slice().sort((a, b) => a.c0 - b.c0 || b.c1 - a.c1);
    let s = "";
    boxes.forEach((b, i) => {
      const c0 = b.c0 - o, c1 = b.c1 - o;
      if (!M.inWindow(ax, c0, c1)) return;
      const inset = 2 * Math.min(2, boxes.filter((p, j) => j < i && p.c1 >= b.c1).length);
      const bx = x(c0), bw = Math.max(x(c1) - bx, 1.5), by = y + 1 + inset, bh = ROWH - 2 - 2 * inset;
      const lbl = loopLabelAt(r, o, ax, x, b, boxes, M.loopBoxLabels(b, ghz).slice(S.LOOPTIER || 0));
      s += `<g class="kt-loopbox" data-loopbox="${b.loop}" data-warp="${r.slot}">`
        + `<rect class="kt-loopboxbg" x="${bx}" y="${by}" width="${bw}" height="${bh}" rx="1"/>`
        + (ax.segs || []).filter((g) => g.fold && g.x1 > bx && g.x0 < bx + bw).map((g) => {
          const hx = Math.max(bx, g.x0);
          return hatchSvg("kt-loopboxcut", hx, by, Math.min(bx + bw, g.x1) - hx, bh, 7);
        }).join("")
        + (lbl ? `<text class="kt-loopboxlbl" x="${lbl.x}" y="${y + ROWH / 2 + 3}">${esc(lbl.text)}</text>` : "")
        + loopBracketSvg(b, o, ax, x, y) + `</g>`;
    });
    return s;
  }
  // Where a box's label goes: the widest of its forms (`tiers`) that fits in a clear stretch of the box,
  // the leftmost such stretch, so no mark drawn inside the box (a point whose last firing was an earlier
  // iteration) and no box that starts inside it covers the words. Across a gap fold's hatch the words
  // keep a halo of the box's fill (kttips.js), so they start where the box does, row after row.
  // {x, text, tier}, or null when even the shortest does not fit anywhere.
  function loopLabelAt(r, o, ax, x, b, boxes, tiers) {
    const lo = x(b.c0 - o), hi = x(b.c1 - o);
    const cuts = r.marks.filter((mk) => mk.fired && !S.HIDE.has(mk.cls) && M.num(mk.c0) != null).map((mk) => {
      const a = x(mk.c0 - o), e = x((M.num(mk.c1) ?? mk.c0) - o);
      return [a - 5, e + 5];
    }).concat(boxes.filter((p) => p !== b && p.c0 > b.c0 && p.c0 < b.c1)
      .map((p) => [x(p.c0 - o), x(p.c1 - o)]))
      .filter(([a, e]) => a < hi && e > lo).sort((p, q) => p[0] - q[0]);
    const gaps = [];
    let at = lo;
    cuts.forEach(([a, e]) => { if (a > at) gaps.push([at, a]); at = Math.max(at, e); });
    if (hi > at) gaps.push([at, hi]);
    for (let tier = 0; tier < tiers.length; tier++) {
      const g = gaps.find(([a, e]) => e - a >= tiers[tier].length * LBL_CH + 8);
      if (g) return { x: g[0] + 4, text: tiers[tier], tier };
    }
    return null;
  }
  // The timeline's one label form (an index into loopBoxLabels): the long or the middle one, whichever
  // the narrowest labelled box drawn holds, so rows whose boxes differ by a few pixels do not flip
  // between forms. A box too narrow for the middle form keeps the shortest ("15 of 16 iterations") or
  // none, and does not drag the others down to it.
  // The form with warp `slot`'s row expanded or collapsed the other way, which is how a dense toggle
  // asks whether its row changes the timeline's form.
  function loopTierWith(slot) {
    const flip = () => { if (S.EXPANDED.has(slot)) S.EXPANDED.delete(slot); else S.EXPANDED.add(slot); };
    flip();
    try { return loopTier(); } finally { flip(); }
  }
  function loopTier() {
    if (!S.MODEL.loopBox) return 0;
    const ax = S.FRAME.ax, ghz = M.clockGhz(S.DATA);
    let tier = 0;
    S.MODEL.groups.forEach((g) => g.rows.forEach((r) => {
      if (!r.loops || !r.loops.length || (S.DENSE && !S.EXPANDED.has(r.slot))) return;
      const o = g.origin - (r.shift || 0), x = (c) => M.mapX(ax, c);
      r.loops.forEach((b) => {
        if (!M.inWindow(ax, b.c0 - o, b.c1 - o)) return;
        const lbl = loopLabelAt(r, o, ax, x, b, r.loops, M.loopBoxLabels(b, ghz));
        if (lbl && lbl.tier < 2) tier = Math.max(tier, lbl.tier);
      });
    }));
    return tier;
  }
  // The hovered box's bracket: an accent line over the row from the first to the last stamp of the
  // last iteration (the marks the hover lights), at that true width, labelled with its cycles beside
  // it, a few px clear: after its end, else before its start, plain words with a halo of the hovered
  // box's fill (no chip that could read as a second box). It sits above the row, over the previous
  // one; on an axis's first row, where the axis words (the ticks' cycles, a fold's label) take the line
  // above, its label goes inside the row instead, over marks the hover dims, so it covers no tick.
  function loopBracketSvg(b, o, ax, x, y) {
    const a = b.c1 - o, e = b.l1 - o;
    // A last iteration with one kept stamp has no length to bracket ("0 cy").
    if (b.l1 == null || !(b.lastCy > 0) || !M.inWindow(ax, a, e)) return "";
    const x0 = x(a), x1 = Math.max(x(e), x0 + 1), ly = Math.max(y - 2, 9);
    const text = "last iteration · " + M.fmtCy(b.lastCy) + " cy";
    const tw = text.length * LBL_CH, ty = ly - 10 < AX ? y + 3 : ly - 10, GAP = 6;
    const tx = x1 + GAP + tw <= ax.x1 ? x1 + GAP : x0 - GAP - tw >= ax.x0 ? x0 - GAP - tw : Math.max(ax.x0, ax.x1 - tw);
    return `<g class="kt-loopbracket"><path d="M${x0} ${ly + 4}V${ly}H${x1}V${ly + 4}"/>`
      + `<text x="${tx}" y="${ty + 7.5}">${esc(text)}</text></g>`;
  }
  // The row's marks in paint order: unfired ones go to the tray, spans and waits are
  // bands (with an issue line when the capture has the producer's issue time), stamps
  // diamonds. Returns {svg, labels, unf}; the hits go into `bands`.
  function marksSvg(r, ax, x, o, y, yb, xt, bands, sets) {
    let s = "", unf = 0;
    const labels = [];
    // Nested spans: the inner one is drawn inset, so both outlines read.
    const spans = r.marks.filter((m) => m.fired && m.band && M.isSpan(m.pt));
    const depth = (mk) => spans.filter((o) => o !== mk && o.c0 <= mk.c0 && o.c1 >= mk.c1
      && (o.c1 - o.c0) > (mk.c1 - mk.c0)).length;
    // A span is a frame only on a row that draws a wait: the frame shows which
    // waits it holds. Alone, a span keeps its thin band (blocks-only captures drawn
    // as frames read as a grid of dashed stripes).
    const framed = spans.length > 0 && M.rowFramesSpans(r.marks, (m) =>
      !(S.HIDE.has(m.cls)) && M.inWindow(ax, m.c0 - o, m.c1 - o));
    // A class-painted row's paths go where the first non-span mark would be.
    let pathsAt = null;
    M.paintOrder(r.marks).forEach((mk) => {
      if (S.HIDE.has(mk.cls)) return;
      // A fired mark point belongs to the tick layer; an unfired one still goes to the tray.
      if (M.isMark(mk.pt) && mk.fired) return;
      if (pathsAt == null && !M.isSpan(mk.pt)) pathsAt = s.length;
      const cc = "kt-c-" + mk.cls
        + (mk.it === "first" ? " kt-first" : mk.ring ? " kt-ring" : "");
      const pin = S.PIN && S.PIN.pid === mk.pid && S.PIN.warp === r.slot
        && (S.PIN.it == null || S.PIN.it === mk.it) ? " kt-pinned" : "";
      const ids = `data-pid="${esc(mk.pid)}" data-warp="${r.slot}" data-it="${esc(mk.it)}"`;
      if (!mk.fired) {
        if (unf++ >= TRAY_MAX) return;
        const cx = xt + 12 + (unf - 1) * 8, cy = y + ROWH / 2;
        s += `<circle class="kt-mark kt-unfired ${cc}${pin}" cx="${cx}" cy="${cy}" `
          + `r="3.2" ${ids} data-unf="1"/>`;
        return;
      }
      const c0 = mk.c0 - o, c1 = mk.c1 - o;
      if (!M.inWindow(ax, c0, c1)) return;
      s += issueSvg(r, mk, ax, x, o, yb, c1, pin, ids);
      if (mk.band) {
        const bx = x(c0), bw = Math.max(x(c1) - bx, 1.5);
        // A span frame is the row's height less its nesting inset, so its edge shows
        // around a wait that fills it and the pointer on that edge means the span.
        const sp = M.isSpan(mk.pt), fr = sp && framed;
        const inset = sp && spans.length > 1 ? Math.min(3, 1.5 * depth(mk)) : 0;
        const by = fr ? y + 1 + inset : yb + inset;
        const bh = fr ? ROWH - 2 - 2 * inset : BARH - 2 * inset;
        const inSet = !!(sets && !sp && !pin);
        if (inSet) setOf(sets, cc).b += `M${bx} ${by}h${bw}v${bh}h${-bw}z`;
        else s += `<rect class="kt-band ${cc}${pin}" x="${bx}" y="${by}" `
          + `width="${bw}" height="${bh}" rx="1.5" ${ids}/>`;
        // Text takes no pointer events: the hit test stays the band's.
        if (bw >= BAND_LBL_PX && mk.wait != null) {
          const span = M.isSpan(mk.pt);
          const nm = span && bw >= 3 * BAND_LBL_PX ? spanShort(mk.pt) + " · " : "";
          labels.push({ span, bracket: M.isBracket(mk.pt), bx, bw,
                        text: nm + M.fmtCy(mk.wait), count: M.fmtCy(mk.wait) });
        }
        // The loop glyph rides the last firing only; class-painted rows leave it out (most of their nodes).
        if (mk.pt.loop && mk.it !== "first" && !mk.ring && !sets)
          s += `<text class="kt-loop" x="${bx + bw + 1}" y="${yb + BARH}">↺</text>`;
        bands.push({ pid: mk.pid, it: mk.it, x0: bx, x1: bx + bw, c0, c1,
                     block: sp, y0: fr ? by - 1 : by, y1: fr ? by + bh + 1 : by + bh,
                     cc, by, bh, set: inSet });
      } else {
        const px = x(c0);
        const inSet = !!(sets && !pin);
        if (inSet) setOf(sets, cc).p += diamondD(px, yb);
        else s += `<path class="kt-mark ${cc}${pin}" d="${diamondD(px, yb)}" ${ids}/>`;
        bands.push({ pid: mk.pid, it: mk.it, x0: px, x1: px, cc, set: inSet });
      }
    });
    if (sets && sets.size) {
      // Every class's waits, then every class's stamps, or stamps sat under the next class's waits.
      let pb = "", pp = "";
      sets.forEach((v, cc) => {
        if (v.b) pb += `<path class="kt-band kt-set ${cc}" d="${v.b}"/>`;
        if (v.p) pp += `<path class="kt-mark kt-set ${cc}" d="${v.p}"/>`;
      });
      const at = pathsAt == null ? s.length : pathsAt;
      s = s.slice(0, at) + pb + pp + s.slice(at);
    }
    return { svg: s, labels, unf };
  }
  // The producer's issue on a wait's band: a tick at issue and a line to the wait's end,
  // from the stamped issue when the capture took one, else total latency back from the end.
  function issueSvg(r, mk, ax, x, o, yb, c1, pin, ids) {
    const total = mk.pt.latency?.per_warp?.total?.[r.sourceIndex];
    if (!(mk.band && Number.isFinite(total) && (!mk.it || mk.it === "last")
        && !mk.ring && !mk.pt.smem_ring && !mk.pt.ring)) return "";
    const stampSlot = mk.pt.producer_stamp?.slot;
    const stamp = Number.isInteger(stampSlot) ? r.warp.clocks?.[stampSlot] : null;
    const issue = Number.isFinite(stamp) ? stamp - o : c1 - total;
    if (!M.inWindow(ax, issue, c1)) return "";
    const ix = x(issue), end = x(c1);
    return `<g class="kt-issue${pin}" ${ids} data-issue-cycle="${issue}" pointer-events="none">`
      + `<path d="M ${ix} ${yb - 2} v ${BARH + 4} M ${ix} ${yb + BARH / 2} H ${end}"/>`
      + `<circle cx="${ix}" cy="${yb + BARH / 2}" r="2" fill="var(--accent)"/>`
      + `<text x="${ix + 4}" y="${yb + BARH - 1}">${issue < ax.cw0 ? "← " : ""}`
      + `${Number.isFinite(stamp) ? "issue" : "≈ issue"}</text></g>`;
  }
  // D2.4 marks: a 1 px tick with a flag, the top layer, keyed by the mark's name; one per firing the view keeps.
  function ticksSvg(r, ax, x, o, y, bands) {
    if (S.HIDE.has("mark")) return "";
    let s = "";
    M.shownTicks(r).forEach((t) => {
      const c = t.c0 - o;
      if (!t.fired || !M.inWindow(ax, c, c)) return;
      const px = x(c);
      const pin = S.PIN && S.PIN.mark === t.name && S.PIN.warp === r.slot
        && (S.PIN.it == null || S.PIN.it === t.it) ? " kt-pinned" : "";
      s += `<g class="kt-tick${pin}${S.MARKLIT === t.name ? " kt-mlit" : ""}" `
        + `data-mark="${esc(t.name)}" data-pid="${esc(t.pid)}" data-warp="${r.slot}" `
        + `data-it="${esc(t.it)}">`
        + `<line x1="${px}" y1="${y + 1}" x2="${px}" y2="${y + ROWH - 1}"/>`
        + `<path d="M ${px} ${y + 1} h 5 l -1.6 2 l 1.6 2 h -5 z"/></g>`;
      bands.push({ pid: t.pid, it: t.it, x0: px, x1: px, mark: t.name });
    });
    return s;
  }
  // The label is the warp focus control (click, Enter or space). A hung warp's label
  // too wide even at the widest column is cut with "…" before the axis.
  function rowLabelSvg(r, lblPrefix, ax, yb, foc) {
    const slow = r.waitTotal != null && r.total ? (r.waitTotal / r.total) > 0.5 : false;
    const L = rowLabel(r, lblPrefix);
    let text = L.text, whole = "";
    const room = Math.floor((ax.x0 - 4 - LBL_GAP) / LBL_CH_W);
    if (L.hang && text.length > room && room > 1) {
      text = text.slice(0, room - 1).trimEnd() + /* not a wait: an abbreviated value or static text. */ "…";
      whole = L.text + ". ";
    }
    const on = S.FOCUS === r.slot;
    const tip = whole + (L.hnote ? L.hnote.charAt(0).toUpperCase() + L.hnote.slice(1) + ". " : "")
      + (r.unplaced ? "NO ENTRY TIME for this warp (it was not captured in the reference launch, or the run "
        + "read no timer), so it is drawn from its own entry and NOT placed on the shared axis. " : "")
      + (lifetimeOnly() ? (on ? "Warp selected. Click or Escape to release." : "Select this warp's lifetime.")
        : on ? "This warp is focused: the SASS gutter shows its own waits; click or Escape to go back"
        : "Click to focus this warp: the SASS gutter then shows its own waits");
    return `<text class="kt-lbl${slow ? " kt-slow" : ""}${foc}${r.unplaced ? " kt-unplaced" : ""}`
      + `${L.hang ? " kt-hanglbl" : ""}" x="4" y="${yb + BARH}" data-lbl="${r.slot}" `
      + `tabindex="${S.ROVE === "l" + r.slot ? 0 : -1}" role="button" `
      + `${r.unplaced ? 'data-unplaced="1" ' : ""}`
      + `aria-pressed="${on ? "true" : "false"}" title="${esc(tip)}"${r.unplaced ? "" : ' data-tip="help"'}>`
      + `${esc(text)}</text>`;
  }
  // The view options: the warp group and SM filter, order, labels, fold, highlight, export.
  function viewControlsHtml() {
    const life = lifetimeOnly(), noTb = M.hasTimeBase(S.DATA) ? "" : " disabled";
    const scope = (M.hasGroups(S.DATA) ? `<label>show <select class="kt-group">`
      + options(["all", "early", "late"].map((g) => [g, g]), S.GROUP) + `</select></label>` : "")
      + `<label title="SM indices or ranges: 0-4 or 0,8,16; blank = every SM" data-tip="help">SM `
      + `<input class="kt-sm" type="text" size="7" placeholder="all" aria-label="SM filter" `
      + `value="${esc(S.SM === "all" ? "" : S.SM)}"${S.MODEL.smError ? ` aria-invalid="true"` : ""}></label>`
      + (S.MODEL.smError ? `<span class="kt-fail">${esc(S.MODEL.smError)}</span>` : "");
    const order = `<label title="Which warps come first; the warps limit keeps the top of this order." `
      + `data-tip="help">order <select class="kt-order">`
      + options([["slot", "warp slot"], ["warp", "warp, ignore SM"], ["start", "start"],
                 ["start-global", "start, ignore SM", noTb],
                 ["wait", "waiting", life ? ` disabled title="${NO_WAITS}"` : ""],
                 ["finish", "completion", noTb]],
                life && S.ORDER === "wait" ? "slot" : S.ORDER) + `</select></label>`;
    const labels = check("kt-descending", S.DESCENDING, "reverse",
                         "Reverse the order, before the warps limit")
      + check("kt-fullid", S.FULLID, "full IDs",
              "Label rows with SM, CTA (g), warp (w) and [start + duration = end] in cycles");
    const fold = check("kt-foldbox", S.FOLD, "fold gaps",
                       "Draw stretches with no stamp as a fixed-width break; off shows the true scale");
    const highlight = check("kt-hovbox", S.HOVERHL, "highlight",
      life ? NO_WAITS : "Hover a band to highlight its instruction and producers.", life, !life);
    const exportButton = button("kt-export", "Download a Chrome trace for Perfetto; timestamps are cycles, "
                                + "not µs", "Perfetto");
    return { scope, order, labels, fold, highlight, export: exportButton };
  }
  // The sticky bar's height and the flag lane's end, for the scroll margins. One layout read per render.
  function holdScrollMargins(bar) {
    if (!hostEl?.style?.setProperty || !S.canvasEl?.querySelector) return;
    const box = (e) => e.getBoundingClientRect();
    KtTips.holdVar(S, hostEl, "--kt-bar-h", (bar ? box(bar).height : 0) + "px");
    const fl = S.canvasEl.querySelector("svg.kt-flags");
    let tail = 0;
    if (fl) {
      // Measured on the drawn row, else (a virtual page not painted yet) the lane's first row height.
      const first = S.MODEL && S.MODEL.groups ? M.splitAxes(S.MODEL.groups).multi[0] : null;
      tail = AX + (first && first.rows.length ? rowHeight(first.rows[0]) : ROWH);
      for (const r of S.canvasEl.querySelectorAll(".kt-wrow, .kt-dense-row")) {
        if (!(fl.compareDocumentPosition(r) & 4)) continue;       // DOCUMENT_POSITION_FOLLOWING
        tail = Math.max(0, box(r).bottom - box(fl).bottom);
        break;
      }
    }
    KtTips.holdVar(S, hostEl, "--kt-flags-tail", tail + "px");
  }
  // Paint the first unpainted virtual page that holds `sel` (the pinned mark, or a loop box) and
  // return that element, or null.
  function paintVirtualPinned(sel = ".kt-pinned") {
    for (const pg of S.canvasEl.querySelectorAll("[data-vpage]")) {
      if (pg.firstChild) continue;
      const g = S.VIRTUAL[Number(pg.dataset.vpage)];
      if (!g) continue;
      pg.innerHTML = groupHtml(g);
      paintPin();
      const el = pg.querySelector(sel);
      if (el) return el;
      pg.innerHTML = "";
      g.rows.forEach(r => S.HITS.delete(r.slot));
    }
    return null;
  }
  // The box the rows scroll in: the first ancestor of the canvas that scrolls
  // vertically (the pane's tab, or the host in full window), else null, the window.
  function rowScroller() {
    for (let el = S.canvasEl; el && el !== document.body; el = el.parentElement) {
      const oy = getComputedStyle(el).overflowY;
      if (oy === "auto" || oy === "scroll" || oy === "overlay") return el;
    }
    return null;
  }
  function stopVirtualRows() {
    if (virtualObserver) { virtualObserver.disconnect(); virtualObserver = null; }
  }
  function observeVirtualRows() {
    if (!S.canvasEl || !S.VIRTUAL.length) return;
    // The margin widens only the observer's root: with the window as root, a page
    // just past the pane's own scroll edge never drew, so Tab could not reach it.
    virtualObserver = new IntersectionObserver(entries => {
      entries.forEach(e => {
        const g = S.VIRTUAL[Number(e.target.dataset.vpage)];
        if (!g) return;
        if (e.isIntersecting && !e.target.firstChild) e.target.innerHTML = groupHtml(g);
        else if (!e.isIntersecting && e.target.firstChild) {
          e.target.innerHTML = "";
          g.rows.forEach(r => S.HITS.delete(r.slot));
        }
      });
      repaintRows();
      if (PINNED.size) followTips();    // a band painted back: its tip follows it again
      fixRove();
      focusPending();
    }, {root: rowScroller(), rootMargin: "500px"});
    S.canvasEl.querySelectorAll("[data-vpage]").forEach(el => virtualObserver.observe(el));
  }
  function toggleExpanded(slot, target) {
    const memo = focusMemo();
    // A row with a loop box changes the line above the rows, which is drawn again, and can change the
    // timeline's label form, which redraws the whole timeline only when it does.
    const boxed = S.MODEL.loopBox && S.MODEL.groups.some((g) => g.rows.some((r) => r.slot === slot
      && r.loops && r.loops.length));
    if (boxed && loopTierWith(slot) !== S.LOOPTIER) {
      if (S.EXPANDED.has(slot)) S.EXPANDED.delete(slot); else S.EXPANDED.add(slot);
      render();
    } else {
      toggleExpandedNow(slot, target);
      const line = boxed && S.canvasEl && S.canvasEl.querySelector(".kt-loopwhy");
      if (line) line.outerHTML = loopWhyHtml();
    }
    fixRove();
    if (memo && S.canvasEl && !hostEl.contains(document.activeElement)) focusAgain(memo);
  }
  function toggleExpandedNow(slot, target) {
    if (S.EXPANDED.has(slot)) S.EXPANDED.delete(slot); else S.EXPANDED.add(slot);
    const page=target.closest("[data-vpage]"), svg=target.closest("svg");
    if (page) {
      const g=S.VIRTUAL[+page.dataset.vpage];
      g.rows.forEach(r => S.HITS.delete(r.slot));
      page.style.height=((g.continued ? 0 : AX)+rowsHeight(g.rows))+"px";
      page.innerHTML=groupSvg(g);
    } else if (svg) {
      const g=S.MODEL.groups.find(g => g.rows.some(r => r.slot === slot));
      if (g) {
        g.rows.forEach(r => S.HITS.delete(r.slot));
        svg.outerHTML = svg.hasAttribute("data-sm") ? groupSvg(g) : compactSvg(M.splitAxes(S.MODEL.groups).compact);
      }
    }
    // A row that grew or shrank may be the flag lane's first.
    holdScrollMargins(S.canvasEl && S.canvasEl.querySelector(".kt-canvasbar"));
    repaintRows();
  }
  function spatialIndex() {
    if (!S.MODEL || !S.FRAME) return null;
    if (!S.SPATIAL_INDEX || S.SPATIAL_INDEX._frame !== S.FRAME) {
      S.SPATIAL_INDEX = KtCanvas.buildSpatialIndex(S.MODEL.groups, S.FRAME,
        { dense: S.DENSE, expanded: S.EXPANDED, hide: S.HIDE, iter: S.ITER });
      S.SPATIAL_INDEX._frame = S.FRAME;
    }
    return S.SPATIAL_INDEX;
  }
  return { canvasBarHtml, canvasHtml, groupHtml, groupSvg, rowHeight, rowsHeight, frame,
           fullWarpLabel, hangLabelWidth, holdScrollMargins, paintVirtualPinned, observeVirtualRows,
           stopVirtualRows, toggleExpanded, rowFrame, spatialIndex,
           hitTestTrack: (px, py) => KtCanvas.hitTestSpatial(spatialIndex(), px, py),
           paintTrack2D: (el, opts) => KtCanvas.paintTrack2D(el, spatialIndex(), opts),
           dispose: () => virtualObserver?.disconnect() };
};
