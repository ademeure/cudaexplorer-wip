"use strict";
// H5 slice, grid, list, statistics, and element-wise diff views.
(function () {
  let FILES, FILE, META, DS, TAB, SL, GRID, DIFF, BMETA, VIEWS,
      SL_COUNT, GRID_ROWS, SLICE_CAP, GRID_MAXC, DIFF_ATOL, DIFF_RTOL, TYPED_MAX,
      esc, base, absOf, api, dsOf, dtypeOf, rawBytes, f32Text, shapeStr,
      bufferGroups, renderView, onBmeta;

  /**
   * Binds shared H5View state and callbacks into the slice/stats/diff part.
   * @param {Object} h Shared state snapshot and orchestrator callbacks.
   * @returns {void}
   */
  function bind(h) {
    ({ FILES, FILE, META, DS, TAB, SL, GRID, DIFF, BMETA, VIEWS,
        SL_COUNT, GRID_ROWS, SLICE_CAP, GRID_MAXC, DIFF_ATOL, DIFF_RTOL, TYPED_MAX,
        esc, base, absOf, api, dsOf, dtypeOf, rawBytes, f32Text, shapeStr,
        bufferGroups, renderView, onBmeta } = h);
  }

  const $ = (id) => document.getElementById(id);

  // why: the file goes to H5Web as stored all the same (a reference, a dimension scale, the size), said in a few words
  function shownChip(d) {
    const s = d && d.display, dt = dtypeOf(d);
    if (!s) return "";
    const [label, tip] = s.why ? [s.why, s.tip || ""]
      : s.as === "hex" ? ["raw bytes", dt + ": no viewer draws it, so each element shows as its bytes in hex, in file order"]
      : ["as " + s.as, dt + " shown as " + s.as + ": the same values, exactly. The file keeps its own bytes."];
    return ` <span class="h5-badge h5-shown" title="${esc(tip)}">${esc(label)}</span>`;
  }
  // Slice says "raw bytes" when the header chip does not already
  const hexSaid = (p) => !!(p.display && p.display.as === "hex") &&
    !(rawBytes(dsOf(DS)) && !dsOf(DS).display.why) ? " · raw bytes in hex" : "";

  function unflatten(i, shape) {
    if (!Array.isArray(shape) || shape.length < 2) return String(i);
    const idx = [];
    let r = i;
    for (let d = shape.length - 1; d >= 0; d--) {
      // Not
      // 0: bitwise ops truncate to int32, wrapping dims >= 2^31.
      const n = Math.max(1, Math.floor(Number(shape[d]) || 1));
      idx.unshift(r % n);
      r = Math.floor(r / n);
    }
    return "[" + idx.join(",") + "]";
  }
  function idxStr(index, shape) {
    if (Array.isArray(index)) return "[" + index.join(",") + "]";
    if (typeof index === "number") return unflatten(index, shape);
    return esc(String(index));
  }
  // isFloat only when explicitly true: counts must never render "42.0".
  function fmtAny(v, isFloat) {
    if (typeof v === "number" || typeof v === "string")
      return esc(vFmt(coerceNum(v), isFloat === true));
    if (v == null) return "";
    return esc(JSON.stringify(v));
  }

  // Every row in the worst table has a nonzero difference. When short decimals
  // hide it (including "3.0" vs "3"), show enough digits to see both values.
  function worstValues(w, isFloat) {
    const a = fmtAny(w.a, isFloat), b = fmtAny(w.b, isFloat);
    if (isFloat && Number(a) === Number(b)) {
      return [esc(String(w.a_exact ?? w.a)), esc(String(w.b_exact ?? w.b))];
    }
    return [a, b];
  }

  function histSvg(h, label) {
    if (!h || !Array.isArray(h.counts) || !h.counts.length) return "";
    const counts = h.counts.map(c => +c || 0);
    const edges = Array.isArray(h.edges) ? h.edges : [];
    const max = Math.max.apply(null, counts.concat([1]));
    const W = 336, H = 64, n = counts.length, bw = W / n;
    let bars = "";
    counts.forEach((c, i) => {
      if (!(c > 0)) return;
      const bh = Math.max(1, (H - 2) * c / max);
      const lo = edges[i], hi = edges[i + 1];
      const t = (lo != null && hi != null)
        ? vFmt(coerceNum(lo), true) + /* not a wait: an abbreviated value or static text. */ " … " + vFmt(coerceNum(hi), true) +
          " : " + c
        : "bin " + i + " : " + c;
      bars += `<rect x="${(i * bw + 0.5).toFixed(1)}" ` +
        `y="${(H - bh).toFixed(1)}" ` +
        `width="${Math.max(0.5, bw - 1).toFixed(1)}" ` +
        `height="${bh.toFixed(1)}" rx="1"><title>${esc(t)}</title></rect>`;
    });
    const lo = edges.length ? vFmt(coerceNum(edges[0]), true) : "";
    const hi = edges.length ? vFmt(coerceNum(edges[edges.length - 1]), true) : "";
    return `<figure class="h5-hist"><figcaption>${esc(label)} ` +
      `<span class="h5-histmax">max bin ` +
      `${esc(String(max))}</span></figcaption>` +
      `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" ` +
      `aria-label="${esc(label)}">${bars}</svg>` +
      `<div class="h5-histaxis"><span>${esc(lo)}</span>` +
      `<span>${esc(hi)}</span></div></figure>`;
  }

  /**
   * Fetches a raw HDF5 file buffer from `/api/h5_raw`.
   * @param {string} path Server path of the HDF5 file.
   * @returns {Promise<{ok: boolean, buf?: ArrayBuffer, status: number, error?: string}>}
   */
  async function fetchRaw(path) {
    const url = "api/h5_raw?path=" + encodeURIComponent(path) + "&display=1";   // the copy H5Web draws
    const get = typeof BuildProfile !== "undefined" && BuildProfile && BuildProfile.fetch ? BuildProfile.fetch : fetch;
    let r;
    try { r = await get(url, { cache: "no-store" }); }
    catch (e) { return { ok: false, status: 0, error: "server unreachable" }; }
    if (!r.ok) {
      let msg = "HTTP " + r.status;
      try { msg = (await r.json()).error || msg; } catch (e2) { /* raw */ }
      return { ok: false, status: r.status, error: msg };
    }
    try { return { ok: true, buf: await r.arrayBuffer() }; }
    catch (e) { return { ok: false, status: 0, error: "the read broke off" }; }
  }

  /**
   * Derives a 2-D grid shape from dataset dimensions, file attributes, or a near-square factorization.
   * @param {Object|null} d Dataset descriptor.
   * @param {Object=} attrs Optional file attributes overriding `META.attrs`.
   * @returns {[number, number]|null}
   */
  function seedShape(d, attrs) {
    if (!d) return null;
    const numel = (Array.isArray(d.shape) ? d.shape : []).reduce((a, b) => a * (+b || 1), 1);
    if (Array.isArray(d.shape) && d.shape.length >= 2)
      return [+d.shape[0], numel / (+d.shape[0] || 1)];
    const at = attrs || (META && META.attrs) || {};
    const num = (k) => { const v = +at[k]; return Number.isFinite(v) && v > 0 ? v : null; };
    const B = num("B"), T = num("T"), C = num("C"), V = num("V"), NH = num("NH");
    const cands = [];
    if (B && T && C) cands.push([B * T, C]);
    if (B && T && V) cands.push([B * T, V]);
    if (B && T && NH && T) cands.push([B * NH * T, T]);
    if (T && C) cands.push([T, C]);
    if (B && T) cands.push([B, T]);
    for (const c of cands) if (c[0] * c[1] === numel) return c;
    if (numel >= 4) {
      const w = Math.round(Math.sqrt(numel));
      for (let c = w; c >= 2; c--) if (numel % c === 0) return [numel / c, c];
    }
    return null;
  }
  function shapeBoxHtml(total) {
    const sh = GRID.shape;
    return `<label class="h5-shape" title="Reshape the flat data as rows × cols; ` +
      `-1 derives one side" data-tip="help">shape ` +
      `<input id="h5ShR" type="text" size="6" placeholder="rows" value="${sh ? sh[0] : ""}"> × ` +
      `<input id="h5ShC" type="text" size="6" placeholder="cols" value="${sh ? sh[1] : ""}">` +
      `</label><button type="button" class="se-btn" id="h5ShGo" title="Apply the shape" data-tip="help">grid</button>` +
      `<button type="button" class="se-btn" id="h5ShOff" ${sh ? "" : "disabled"}>list</button>` +
      `<span class="se-note">${esc(String(total))} elements</span>`;
  }
  // total: the dataset's element count. Typing one side sets the other when the elements split evenly, so the grid
  // covers them all; a pair that cannot cover them is marked and the grid button waits for one that can.
  let markShape = () => {};   // marks the shape pair on screen again (keepPlace puts typed text back)
  function wireShapeBox(el, total) {
    const r = $("h5ShR"), c = $("h5ShC"), go = $("h5ShGo"), off = $("h5ShOff");
    const n = Number(total);
    const fits = () => {
      const rv = parseInt(r.value, 10), cv = parseInt(c.value, 10);
      if (rv === -1) return cv >= 1 && n % cv === 0;
      if (cv === -1) return rv >= 1 && n % rv === 0;
      return rv >= 1 && cv >= 1 && rv * cv === n;
    };
    const mark = () => {
      const bad = !fits() && !!(r.value || c.value);
      [r, c].forEach(i => i.setAttribute("aria-invalid", String(bad)));
      if (go) go.disabled = bad;
    };
    const follow = (from, to) => () => {
      const v = parseInt(from.value, 10);
      if (v >= 1 && n % v === 0) to.value = String(n / v);
      mark();
    };
    if (r && c && n > 0) { r.oninput = follow(r, c); c.oninput = follow(c, r); markShape = mark; }
    const apply = () => {
      const rv = parseInt((r || {}).value, 10), cv = parseInt((c || {}).value, 10);
      if (!Number.isFinite(rv) || !Number.isFinite(cv) || (rv < 1 && rv !== -1) || (cv < 1 && cv !== -1)) return;
      if (n > 0 && r && c && !fits()) return;
      GRID.shape = [rv, cv]; SL.offset = 0; renderSlice(el);
    };
    if (go) go.onclick = apply;
    [r, c].forEach(i => { if (i) i.onkeydown = (ev) => { if (ev.key === "Enter") apply(); }; });
    if (off) off.onclick = () => { GRID.shape = null; SL.offset = 0; renderSlice(el); };
  }
  // app.js has the main ramp; this standalone fallback keeps the pane working alone.
  function heat(t) {
    if (typeof window.viridis === "function") return window.viridis(t);
    t = Math.max(0, Math.min(1, t));
    const r = Math.round(68 + t * (253 - 68)), g = Math.round(1 + t * (231 - 1)),
          b = Math.round(84 + (t < 0.5 ? t * 2 * (140 - 84) : (140 - (t - 0.5) * 2 * (140 - 37))));
    return `rgb(${r},${g},${b})`;
  }
  // The reader's window of ds in file, as a grid when a shape is set.
  function sliceAsk(file, ds, at) {
    const shape = at ? at.shape : GRID.shape;
    const req = { path: file, dataset: ds, offset: at ? at.offset : SL.offset, count: SL.count, stride: 1 };
    if (shape) {
      req.shape = shape;
      // the grid draws at most GRID_MAXC columns, so a wider row comes back cut to those (h5_slice col_count)
      const cols = shape[1] > 0 ? shape[1] : 1, drawn = Math.min(cols, GRID_MAXC);
      if (drawn < cols) req.col_count = drawn;
      req.count = Math.max(1, sliceRows(drawn) * drawn);
    }
    return req;
  }
  // The rows one grid page holds: the box's rows, within SLICE_CAP values of rowLen each.
  function sliceRows(rowLen) { return Math.max(1, Math.min(GRID.rows, Math.floor(SLICE_CAP / Math.max(1, rowLen)))); }
  // What a view's content shows, by its first node: a view already showing this dataset keeps its values until its
  // own read lands, so a re-run's file (or a reader's tab move while one draws) changes them in place and never
  // flashes a wait line. Anything else painted there replaces that node, and with it the mark.
  const SHOWS = new WeakMap();
  const showing = (el, key) => !!el.firstElementChild && SHOWS.get(el.firstElementChild) === key;
  const markShown = (el, key) => { if (el.firstElementChild) SHOWS.set(el.firstElementChild, key); };

  /**
   * Fetches and renders the Slice view (2-D grid or flat list) in `el`.
   * @param {HTMLElement} el View container element.
   * @returns {Promise<void>}
   */
  async function renderSlice(el) {
    const v = VIEWS.begin(), file = FILE, ds = DS;
    if (GRID.seeded !== file + "\u0000" + ds) {
      GRID.seeded = file + "\u0000" + ds;
      GRID.shape = seedShape(dsOf(ds));
    }
    if (!showing(el, "slice\u0000" + ds)) el.innerHTML = `<div class="h5-empty">${KElapsed.wait("slicing…")}</div>`;
    const p = await api("h5_slice", sliceAsk(file, ds), v.signal);
    if (!v.live() || file !== FILE || ds !== DS) return;
    if (GRID.shape && !p.ok) {
      // A refused shape must not strand the tab: say why and fall back to the list.
      const why = p.error;
      GRID.shape = null;
      el.innerHTML = `<div class="h5-empty"><span class="badge bad">shape refused</span> ${esc(why)}</div>`;
      const p2 = await api("h5_slice", { path: file, dataset: ds, offset: 0, count: SL.count, stride: 1 }, v.signal);
      if (!v.live() || file !== FILE || ds !== DS) return;
      if (p2.ok) {
        renderList(el, p2, `<div class="h5-empty"><span class="badge bad">shape refused</span> ${esc(why)}</div>`);
        markShown(el, "slice\u0000" + ds);
      }
      return;
    }
    paintSlice(el, p);
  }
  function paintSlice(el, p) {
    if (GRID.shape && p.ok && p.grid) renderGrid(el, p);
    else renderList(el, p, "");
    if (p.saved_outputs) el.insertAdjacentHTML("beforeend", savedNote(p));
    if (p.ok) markShown(el, "slice\u0000" + DS);
  }
  // The grid's colours: 64 steps of the heat ramp, one class each in a stylesheet built once (a class per cell draws
  // far faster than 65,536 inline styles, and 64 steps look the same as a continuous ramp).
  const HEAT_STEPS = 64;
  let heatSheet = null;
  function heatClasses() {
    if (heatSheet || typeof CSSStyleSheet === "undefined" || !document.adoptedStyleSheets) return;
    heatSheet = new CSSStyleSheet();
    const rules = [];
    for (let i = 0; i < HEAT_STEPS; i++) rules.push(`table.h5-grid td.h5-h${i} { background: ${heat(i / (HEAT_STEPS - 1))}; }`);
    heatSheet.replaceSync(rules.join("\n"));
    document.adoptedStyleSheets = [...document.adoptedStyleSheets, heatSheet];
  }
  // A cell's tip ([row,col] = value (flat index)) is written when the pointer first comes onto it, not for every
  // cell. It is written in the window's capture phase, before the page's tooltip layer (tooltips.js, in the
  // document's capture phase) reads titles, so the layer shows it on the first hover and mutes it with tips off.
  // A 16-bit float's tip says the float32 H5Web shows in its Exact notation (``exact`` gives it by the cell's row in
  // the window and its column), where the cell itself shows it rounded.
  const GRID_TIPS = new WeakMap();
  function gridTips(table, g, exact) { if (table) GRID_TIPS.set(table, { g, exact }); }
  window.addEventListener("mouseover", (ev) => {
    const td = ev.target && ev.target.closest ? ev.target.closest("table.h5-grid td.h5-cell") : null;
    if (!td || td.hasAttribute("title") || td.hasAttribute("data-kstip") || td.classList.contains("h5-cell-na")) return;
    const tip = GRID_TIPS.get(td.closest("table"));
    if (!tip) return;
    const g = tip.g, wr = td.parentElement.rowIndex - 1, r = g.row0 + wr, c = td.cellIndex - 1;
    td.title = `[${r},${c}] = ${tip.exact ? tip.exact(wr, c) : td.textContent} (flat ${r * g.cols + c})`;
  }, true);
  function renderGrid(el, p) {
    const g = p.grid, vals = p.values || [], isF = isFloatDtype(p.dtype);
    const hex = !!(p.display && p.display.as === "hex");     // each value is an element's bytes in hex
    const f32 = !!(p.display && p.display.as === "float32");
    const cols = g.cols, nrows = g.nrows;
    // a row holds its first col_count values when the serve cut it to the columns drawn (sliceAsk)
    const rowLen = g.col_count || cols;
    // a row wider than a page's cap comes back cut to the cap, and the line says so
    const cut = rowLen < Math.min(cols, GRID_MAXC);
    let mn = Infinity, mx = -Infinity;
    if (!hex) vals.forEach(v => { const x = coerceNum(v); if (Number.isFinite(x)) { if (x < mn) mn = x; if (x > mx) mx = x; } });
    const span = (mx > mn) ? (mx - mn) : 1;
    const shownCols = Math.min(cols, GRID_MAXC, rowLen);
    heatClasses();
    let head = `<tr><th class="h5-idx"></th>`;
    for (let c = 0; c < shownCols; c++) head += `<th>${c}</th>`;
    if (cols > shownCols) head +=  `<th>${/* not a wait: an abbreviated value or static text. */ "…"} +${cols - shownCols}</th>`;
    head += `</tr>`;
    const rows = [];
    for (let r = 0; r < nrows; r++) {
      let tr = `<tr><td class="h5-idx">${g.row0 + r}</td>`;
      for (let c = 0; c < shownCols; c++) {
        const i = r * rowLen + c;
        if (i >= vals.length) { tr += `<td class="h5-cell h5-cell-na"></td>`; continue; }
        if (hex) { tr += `<td class="h5-cell">${esc(vals[i])}</td>`; continue; }
        const x = coerceNum(vals[i]);
        const fin = Number.isFinite(x);
        // A non-finite cell takes the theme's NaN token, never a literal colour.
        const t = fin ? (x - mn) / span : 0;
        const tint = !fin ? " h5-cell-nan" : heatSheet ? ` h5-h${Math.round(t * (HEAT_STEPS - 1))}` : "";
        const style = fin && !heatSheet ? ` style="background:${heat(t)}"` : "";
        tr += `<td class="h5-cell${fin && t > 0.6 ? " h5-cell-dk" : ""}${tint}"${style}>${esc(vFmt(x, isF))}</td>`;
      }
      if (cols > shownCols) tr +=  `<td class="h5-cell h5-cell-na">${/* not a wait: an abbreviated value or static text. */ "…"}</td>`;
      rows.push(tr + `</tr>`);
    }
    const end = g.row0 + nrows;
    // a window holds at most SLICE_CAP values, so a page may hold fewer rows than the box asks: prev and next step by
    // the rows a page holds, and the line says why it drew fewer
    const per = sliceRows(rowLen);
    const capped = (per < GRID.rows ? ` (${per} of the ${GRID.rows} rows asked: a page holds ` +
      `${SLICE_CAP.toLocaleString("en-US")} values)` : "") +
      (cut ? ` (each row cut to its first ${rowLen.toLocaleString("en-US")} values: a page holds ` +
       `${SLICE_CAP.toLocaleString("en-US")})` : "");
    const ctlHtml = `<div class="h5-slicectl">` + shapeBoxHtml(p.total) +
      `<label>rows <input id="h5Rows" type="number" min="1" max="4096" value="${GRID.rows}"></label>` +
      // prev and next stay side by side, and move to the next line together
      `<span class="h5-pager"><button type="button" class="se-btn" id="h5Prev" ${g.row0 <= 0 ? "disabled" : ""}>` +
      `&#9664; prev</button><button type="button" class="se-btn" id="h5Next" ${end >= g.rows ? "disabled" : ""}>` +
      `next &#9654;</button></span>` +
       `<span class="se-note">rows ${g.row0}${/* not a wait: an abbreviated value or static text. */ "…"}${end} of ${g.rows} × ${cols} cols${capped} · ` +
      `${esc(dtypeOf(p))}${hex ? hexSaid(p) : ` · window min ${esc(vFmt(mn, isF))} max ${esc(vFmt(mx, isF))}`}` +
      `</span></div>`;
    el.innerHTML = ctlHtml + `<div class="h5-scroll h5-gridscroll"><table class="h5-grid">` +
      `<thead>${head}</thead><tbody>${rows.join("")}</tbody></table></div>`;
    gridTips(el.querySelector("table.h5-grid"), g,
      f32 ? (wr, c) => f32Text(coerceNum(vals[wr * rowLen + c])) : null);
    wireShapeBox(el, p.total);
    const rowsIn = $("h5Rows");
    if (rowsIn) rowsIn.onchange = () => {
      GRID.rows = Math.min(4096, Math.max(1, parseInt(rowsIn.value, 10) || GRID_ROWS)); renderSlice(el); };
    const prev = $("h5Prev"), next = $("h5Next");
    if (prev) prev.onclick = () => { SL.offset = Math.max(0, (g.row0 - per) * cols); renderSlice(el); };
    if (next) next.onclick = () => { SL.offset = end * cols; renderSlice(el); };
  }
  function renderList(el, p, prefixHtml) {
    if (!p.ok) {
      el.innerHTML = `<div class="h5-empty"><span class="badge bad">slice ` +
        `failed</span> ${esc(p.error)}` +
        `</div>`;
      return;
    }
    const vals = p.values || [];
    const total = p.total != null ? p.total : vals.length;
    const isF = isFloatDtype(p.dtype);
    const hex = !!(p.display && p.display.as === "hex");     // each value is an element's bytes in hex
    const f32 = !!(p.display && p.display.as === "float32");
    const end = SL.offset + vals.length;
    const ctlHtml = (prefixHtml || "") + `<div class="h5-slicectl">` + shapeBoxHtml(total) +
      `<label>offset <input id="h5Off" type="number" min="0" ` +
      `value="${SL.offset}" size="8"></label>` +
      `<label>count <input id="h5Cnt" type="number" min="1" max="4096" ` +
      `value="${SL.count}"></label>` +
      `<span class="h5-pager"><button type="button" class="se-btn" id="h5Prev" ` +
      `${SL.offset <= 0 ? "disabled" : ""}>&#9664; prev</button><button type="button" class="se-btn" id="h5Next" ` +
      `${end >= total ? "disabled" : ""}>next &#9654;</button></span>` +
       `<span class="se-note">${SL.offset}${/* not a wait: an abbreviated value or static text. */ "…"}${end} of ${esc(String(total))} · ` +
      `${esc(dtypeOf(p))} ${esc(shapeStr(p.shape))}${hexSaid(p)}</span></div>`;
    const rows = vals.map((v, i) =>
      `<tr><td class="h5-idx">${esc(unflatten(SL.offset + i, p.shape))}</td>` +
      `<td>${hex ? esc(String(v)) : f32 ? esc(f32Text(coerceNum(v))) : fmtAny(v, isF)}</td></tr>`).join("");
    el.innerHTML = ctlHtml +
      `<div class="h5-scroll"><table class="h5-tab-values">` +
      `<thead><tr><th>index</th><th>value</th></tr></thead>` +
      `<tbody>${rows || `<tr><td colspan="2">empty window</td></tr>`}` +
      `</tbody></table></div>`;
    wireShapeBox(el, total);
    const reslice = () => {
      SL.offset = Math.max(0, parseInt(($("h5Off") || {}).value, 10) || 0);
      SL.count = Math.min(4096,
        Math.max(1, parseInt(($("h5Cnt") || {}).value, 10) || SL_COUNT));
      renderSlice(el);
    };
    const off = $("h5Off"), cnt = $("h5Cnt");
    [off, cnt].forEach(inp => { if (inp) inp.onchange = reslice; });
    const prev = $("h5Prev"), next = $("h5Next");
    if (prev) prev.onclick = () => {
      SL.offset = Math.max(0, SL.offset - SL.count); renderSlice(el); };
    if (next) next.onclick = () => {
      SL.offset = SL.offset + SL.count; renderSlice(el); };
  }

  /**
   * Fetches and renders the Stats summary and histograms in `el`.
   * @param {HTMLElement} el View container element.
   * @returns {Promise<void>}
   */
  async function renderStats(el) {
    if (rawBytes(dsOf(DS))) { el.innerHTML = `<div class="h5-empty">Stats needs numbers.</div>`; return; }
    const v = VIEWS.begin(), file = FILE, ds = DS;
    if (!showing(el, "stats\u0000" + ds)) el.innerHTML = `<div class="h5-empty">${KElapsed.wait("computing stats…")}</div>`;
    const p = await api("h5_stats", { path: file, dataset: ds, bins: 40 }, v.signal);
    if (!v.live() || file !== FILE || ds !== DS) return;
    paintStats(el, p, ds);
  }
  function paintStats(el, p, ds) {
    if (!p.ok) {
      el.innerHTML = `<div class="h5-empty"><span class="badge bad">stats ` +
        `failed</span> ${esc(p.error)}` +
        `</div>` + savedNote(p);
      return;
    }
    const isF = isFloatDtype((dsOf(ds) || {}).dtype || p.dtype);
    const cell = (label, v, float) =>
      `<div class="h5-stat">` +
      `<span class="h5-statlab">${esc(label)}</span>` +
      `<span class="h5-statval">${fmtAny(v, float)}</span></div>`;
    const bad = (n) => (typeof n === "number" && n > 0) ? " h5-statbad" : "";
    el.innerHTML = `<div class="h5-stats">` +
      cell("min", p.min, isF) + cell("max", p.max, isF) +
      cell("mean", p.mean, true) + cell("std", p.std, true) +
      cell("absmax", p.absmax, isF) +
      cell("numel", p.numel, false) +
      `<div class="h5-stat${bad(p.nan_count)}">` +
      `<span class="h5-statlab">NaN</span><span class="h5-statval">` +
      `${fmtAny(p.nan_count, false)}</span></div>` +
      `<div class="h5-stat${bad(p.inf_count)}">` +
      `<span class="h5-statlab">Inf</span><span class="h5-statval">` +
      `${fmtAny(p.inf_count, false)}</span></div>` +
      cell("zeros", p.zero_count, false) +
      `</div>` +
      histSvg(p.histogram, "value histogram") +
      histSvg(p.abs_log_histogram, "|value| log histogram") + savedNote(p);
    markShown(el, "stats\u0000" + ds);
  }
  // The serve's sentence when Saved outputs cut short the output a read reaches past (h5_ops.py _with_saved): the
  // stats, a slice or a comparison then covers only what the run saved.
  const savedNote = (p) => (p && p.saved_outputs ? `<div class="h5-empty h5-saved-note">${esc(p.saved_outputs)}</div>` : "");
  // what Keep previous H5 keeps here, where a compared run's file is gone (serve/h5_ops.py, `kept`)
  const keptNote = (p) => (p && p.kept ? `<div class="h5-empty h5-kept-note">${esc(p.kept)}</div>` : "");

  /**
   * Picks the default `(ref, out)` comparison pair for the output buffer containing `key`.
   * @param {Array<Object>} datasets File dataset descriptors.
   * @param {string|null} key Selected dataset key.
   * @returns {{a: string, b: string}|null}
   */
  function defaultDiffPair(datasets, key) {
    const g = bufferGroups(datasets || []);
    const buf = key != null && g.outputs.find(b => b.roles.some(x => x.key === key));
    const out = buf && buf.roles.find(x => x.role === "out");
    const ref = buf && (buf.roles.find(x => x.role === "ref" && x.buffer_role !== "expected")
      || buf.roles.find(x => x.buffer_role === "expected" || x.role === "expected"));
    return out && ref ? { a: ref.key, b: out.key } : null;
  }

  // The tolerance the run checked dataset key's buffer with: the run file's tol attr, {buffer: {atol, rtol}}
  // (serve/run_h5.py). The buffer is the one the buffer manifest names for the dataset's param, else its output group.
  // A missing number is the run's default, 1e-5 (launch/base.py:RUN_DEFAULT_TOL). null when the file has none.
  function fileTol(meta, key) {
    const attrs = (meta && meta.attrs) || {};
    const json = (v) => { if (typeof v !== "string") return v; try { return JSON.parse(v); } catch (_) { return null; } };
    const tol = json(attrs.tol), ds = (meta && meta.datasets) || [];
    const d = key != null && ds.find(x => x.key === key);
    if (!d || !tol || typeof tol !== "object") return null;
    const man = json(attrs.buffer_manifest);
    const named = Array.isArray(man) && d.param != null && man.find(b => b && b.param === d.param);
    const name = named ? String(named.name)
      : (bufferGroups(ds).outputs.find(b => b.roles.some(r => r.key === key)) || {}).name;
    const t = name != null && Object.prototype.hasOwnProperty.call(tol, name) ? tol[name] : null;
    if (!t || typeof t !== "object") return null;
    const num = (v) => typeof v === "number" && isFinite(v) && v >= 0 ? String(v) : "1e-5";
    return { name, atol: num(t.atol), rtol: num(t.rtol) };
  }
  // The tolerance a diff of A in the file at path, which meta describes, uses: what the reader typed for that file's
  // A, else the file's own.
  const typedKey = (path, a) => path + "\u0000" + a;
  function diffTol(path, meta) {
    const own = DIFF.a != null ? DIFF.typed.get(typedKey(path, DIFF.a)) : null;
    if (own) return { atol: own.atol, rtol: own.rtol, from: null, reference: "b" };
    const t = fileTol(meta, DIFF.a);
    const pair = !DIFF.bpath && defaultDiffPair((meta && meta.datasets) || [], DIFF.a);
    // A recorded run compares its output against its reference. Other manual pairs keep the diff API's B reference.
    const reference = pair && pair.a === DIFF.a && pair.b === DIFF.b ? "a" : "b";
    return t ? { atol: t.atol, rtol: t.rtol, from: t.name, reference }
      : { atol: DIFF_ATOL, rtol: DIFF_RTOL, from: null, reference: "b" };
  }

  // compare.js owns the A / B choosers; B is always the user's pick, never guessed from shapes.
  let CMP = null;                  // the component instance, built ONCE
  function diffChoices(slot) {
    const roleGroups = (list, cur) => {
      const g = new Map();
      (list || []).forEach(d => {
        const k = d.role || "tensor";
        if (!g.has(k)) g.set(k, []);
        g.get(k).push({ value: d.key, label: d.key + " " + shapeStr(d.shape),
          title: d.key + " " + shapeStr(d.shape) + " " + (d.dtype || ""),
          current: cur != null && cur === d.key });
      });
      return [...g].map(([label, rows]) => ({ label, rows }));
    };
    const ds = (META && META.datasets) || [];
    if (slot === "a") return roleGroups(ds, DIFF.a != null ? DIFF.a : DS);
    if (slot === "b")
      return roleGroups(DIFF.bpath ? ((BMETA && BMETA.datasets) || []) : ds,
                        DIFF.b);
    const g = new Map();
    FILES.forEach(f => {
      const k = f.root || "(files)";
      if (!g.has(k)) g.set(k, []);
      g.get(k).push({ value: absOf(f), label: f.path, title: absOf(f),
                      current: DIFF.bpath === absOf(f) });
    });
    return [{ label: "", rows: [{ value: "", label: "(this file)",
                                  current: !DIFF.bpath }] }]
      .concat([...g].map(([label, rows]) => ({ label, rows })));
  }

  /**
   * Renders the Diff controls and either paints `ready` results or triggers a fresh comparison.
   * @param {HTMLElement} el View container element.
   * @param {({p: Object, acc: (Object|null)}|null)=} ready Pre-fetched diff payload for in-place updates.
   * @returns {void}
   */
  function renderDiff(el, ready) {
    if (DIFF.bpath && !BMETA) {          // lazy-read the B file's datasets
      el.innerHTML = `<div class="h5-empty">${KElapsed.wait(`reading ${esc(base(DIFF.bpath))}…`)}</div>`;
      const v = VIEWS.begin(), bp = DIFF.bpath;
      api("h5_meta", { path: bp }, v.signal).then(p => {
        if (!v.live() || DIFF.bpath !== bp || TAB !== "diff") return;
        const nextBmeta = p.ok ? p : { ok: false, error: p.error, datasets: [] };
        BMETA = nextBmeta;
        if (typeof onBmeta === "function") onBmeta(nextBmeta);
        renderView();
      });
      return;
    }
    if (!CMP) CMP = Compare.create({ id: "h5Cmp", choices: diffChoices,
      slots: [
        { key: "a", label: "A", title: "dataset A (reference)" },
        { key: "bf", label: "B file", title: "The B side's file: pick " +
          "another one to diff across files" },
        { key: "b", label: "B", title: "dataset B (candidate)", unset: "pick a buffer to compare with" }],
      empty: () => "no datasets to choose from in this file",
      onChange: (sel, what) => {
        VIEWS.cancel();      // drop any diff in flight
        if (what === "bf") {
          DIFF.bpath = sel.bf || null;
          BMETA = null;
          if (typeof onBmeta === "function") onBmeta(null);
          DIFF.b = null;     // re-pick B in the new B file
        } else { DIFF.a = sel.a; DIFF.b = sel.b; }
        renderView();
      } });
    // A run file's output buffer opens the Diff tab on ref_<b> vs out_<b>.
    if (DIFF.a == null && DIFF.b == null && !DIFF.bpath) {
      const pair = defaultDiffPair((META && META.datasets) || [], DS);
      if (pair) { DIFF.a = pair.a; DIFF.b = pair.b; }
    }
    CMP.set("bf", DIFF.bpath || "");
    if (!CMP.set("a", DIFF.a)) CMP.set("a", null);
    if (!CMP.set("b", DIFF.b)) CMP.set("b", null);
    CMP.refresh();
    DIFF.a = CMP.sel().a;
    DIFF.b = CMP.sel().b;
    const tol = diffTol(FILE, META);
    DIFF.atol = tol.atol; DIFF.rtol = tol.rtol; DIFF.tolFrom = tol.from; DIFF.reference = tol.reference;
    // the result of this same diff on screen carries over the rebuild, and stays until the new read lands
    const was = $("h5DiffOut"), keep = was && showing(was, diffKey()) ? was : null;
    // atol, rtol and where they came from sit together; the note keeps its place while the reader types over them
    el.innerHTML = `<div class="h5-diffctl"><span class="h5-tolgrp">` +
      `<label>atol <input id="h5Atol" value="${esc(DIFF.atol)}"></label>` +
      `<label>rtol <input id="h5Rtol" value="${esc(DIFF.rtol)}"></label>` +
      (DIFF.tolFrom != null ? `<span class="h5-tolfrom" title="The tolerance this run checked ` +
        `${esc(DIFF.tolFrom)} with" data-tip="help">run's tolerance</span>` : "") + `</span>` +
      `<label title="How many worst elements to list" data-tip="help">worst ` +
      `<input id="h5WorstK" type="number" min="1" max="256" ` +
      `value="${DIFF.worst_k}"></label>` +
      `<button type="button" class="se-btn" id="h5DiffGo">compare</button>` +
      `</div><div id="h5DiffOut"></div>`;
    el.querySelector(".h5-diffctl").prepend(CMP.el);
    if (keep) $("h5DiffOut").replaceWith(keep);
    // the boxes' numbers become the diff's; only a change drops a diff in flight, so Enter's diff survives the change
    // event that follows it
    const commit = (id) => {
      const atol = ($("h5Atol") || {}).value || DIFF.atol, rtol = ($("h5Rtol") || {}).value || DIFF.rtol;
      const k = Math.min(256, Math.max(1, parseInt(($("h5WorstK") || {}).value, 10) || 16));
      if (atol === DIFF.atol && rtol === DIFF.rtol && k === DIFF.worst_k) return;
      VIEWS.cancel();      // drop any diff in flight
      DIFF.atol = atol; DIFF.rtol = rtol; DIFF.worst_k = k;
      // the reader's own tolerance holds for this A while the file stays open
      if (id !== "h5WorstK" && DIFF.a != null) {
        DIFF.reference = "b";            // a manually typed tolerance keeps the manual diff's established convention
        const key = typedKey(FILE, DIFF.a);
        DIFF.typed.delete(key);          // a Map keeps insertion order: the newest goes last, the oldest goes first
        DIFF.typed.set(key, { atol, rtol });
        if (DIFF.typed.size > TYPED_MAX) DIFF.typed.delete(DIFF.typed.keys().next().value);
      }
    };
    ["h5Atol", "h5Rtol", "h5WorstK"].forEach(id => {
      const e = $(id);
      if (!e) return;
      e.onchange = () => commit(id);
      // Enter compares, as the compare button does
      e.onkeydown = (ev) => {
        if (ev.key !== "Enter" || ev.isComposing) return;
        ev.preventDefault();
        commit(id);
        runDiff();
      };
      // the note hides as the reader types, keeping its room, so nothing beside it moves
      if (id !== "h5WorstK") e.oninput = () => {
        const from = el.querySelector(".h5-tolfrom");
        if (from) from.classList.add("h5-tolfrom-off");
      };
    });
    const go = $("h5DiffGo");
    if (go) go.onclick = runDiff;
    if (ready) {
      paintDiff($("h5DiffOut"), ready.p, ready.acc);
      if (ready.p && ready.p.ok) markShown($("h5DiffOut"), diffKey());
    }
    else if (DIFF.a && (rawBytes(dsOf(DIFF.a)) || (DIFF.b != null && (DIFF.bpath || DIFF.a !== DIFF.b))))
      runDiff();             // raw bytes in A say at once that Diff needs numbers, before any B is picked
    else if (DIFF.a) {
      const out0 = $("h5DiffOut");
      if (out0) out0.innerHTML = `<div class="h5-empty">Pick another buffer or run as B to compare ` +
        `${esc(DIFF.a)} with.</div>`;
    }
  }

  async function runDiff() {
    const out = $("h5DiffOut");
    if (!out || !DIFF.a) return;
    const inB = (k) => DIFF.bpath ? ((BMETA && BMETA.datasets) || []).find(d => d.key === k) : dsOf(k);
    if (rawBytes(dsOf(DIFF.a)) || (DIFF.b && rawBytes(inB(DIFF.b)))) {
      out.innerHTML = `<div class="h5-empty">Diff needs numbers.</div>`;
      return;
    }
    if (!DIFF.b) return;
    if (DIFF.a === DIFF.b && !DIFF.bpath) {
      out.innerHTML = `<div class="h5-empty">A and B are the same buffer. Pick another buffer or run as ` +
        `B.</div>`;
      return;
    }
    const v = VIEWS.begin(), file = FILE, key = diffKey();
    if (!showing(out, key))
      out.innerHTML = `<div class="h5-empty">${KElapsed.wait(`diffing ${esc(DIFF.a)} vs ${esc(DIFF.b)}` +
        (DIFF.bpath ? ` @ ${esc(base(DIFF.bpath))}` : "") + "…")}</div>`;
    const p = await api("h5_diff", diffAsk(file, DIFF.a, DIFF.b), v.signal);
    if (!v.live() || file !== FILE || !$("h5DiffOut")) return;
    paintDiff(out, p, null);
    if (p.ok) markShown(out, key);
  }
  // Which diff a result shows: its datasets, B file and tolerances
  const diffKey = () => ["diff", DIFF.a, DIFF.b, DIFF.bpath || "", DIFF.atol, DIFF.rtol, DIFF.worst_k,
                         DIFF.reference].join("\u0000");

  /**
   * Builds the request body for `/api/h5_diff` or `/api/h5_accuracy`.
   * @param {string} file Path of the primary HDF5 file.
   * @param {string} a Dataset A key.
   * @param {string} b Dataset B key.
   * @param {boolean=} acc When true, build the compact body for `h5_accuracy`.
   * @param {Object=} tol Tolerance override object (`{atol, rtol, reference}`).
   * @returns {Object}
   */
  function diffAsk(file, a, b, acc, tol) {
    const t = tol || DIFF;
    const req = acc ? { path_a: file, dataset_a: a, dataset_b: b }
      : { path_a: file, dataset_a: a, dataset_b: b, atol: parseFloat(t.atol) || 0,
          rtol: parseFloat(t.rtol) || 0, worst_k: DIFF.worst_k, reference: t.reference || "b" };
    if (DIFF.bpath) req.path_b = DIFF.bpath;
    return req;
  }
  // acc: the error visuals' reply when it was read with the diff (a re-run's paint in place), else read here.
  function paintDiff(out, p, acc) {
    const v = VIEWS.now(), file = FILE;
    if (!p.ok) {
      out.innerHTML = `<div class="h5-empty"><span class="badge bad">diff ` +
        `failed</span> ${esc(p.error)}` +
        `</div>` + keptNote(p) + savedNote(p);
      return;
    }
    const shape = p.shape || (dsOf(DIFF.a) || {}).shape;
    const isF = isFloatDtype((dsOf(DIFF.a) || {}).dtype);
    const helpTip = (title) => title
      ? ` title="${esc(title)}" data-tip="help"` : "";
    const chip = (label, v, float, cls, title) =>
      `<span class="h5-diffchip${cls ? " " + cls : ""}"` +
      `${helpTip(title)}>${esc(label)} ` +
      `<b>${fmtAny(v, float)}</b></span>`;
    const acct = (label, o, title) => {
      if (o == null) return "";
      if (typeof o !== "object") return chip(label, o, false, null, title);
      const txt = Object.keys(o).map(k => k + " " + o[k]).join(" · ");
      // Matching NaN/Inf on both sides is agreement: only a mismatch is bad.
      const bad = (typeof o.mismatch === "number")
        ? o.mismatch > 0
        : Object.keys(o).some(k => typeof o[k] === "number" && o[k] > 0);
      return `<span class="h5-diffchip${bad ? " h5-diffbad" : ""}"` +
        `${helpTip(title)}>${esc(label)} <b>${esc(txt)}</b></span>`;
    };
    const reference = p.reference === "a" ? "A" : "B";
    let html = `<div class="h5-verdict">` +
      // The serve's word and the tolerance it judged with (run_outcome.diff_reading), as History and the strip print.
      `<span class="badge ${p.allclose && p.word ? "ok" : "bad"}"${helpTip((p.tolerance || {}).text)}>` +
        `${esc(p.word || "no verdict")}</span>` +
      // a largest difference the server could not take exactly (h5x max_abs_approximate) says it is rounded
      (p.max_abs_approximate
        ? chip("max |Δ| ≈", p.max_abs, true, null, "Approximate: float64 cannot hold this difference exactly")
        : chip("max |Δ|", p.max_abs, true)) +
      // max rel leaves out differences from a zero reference, whose share is undefined: they are counted beside it
      (p.max_rel != null || !(p.zero_ref_diffs > 0)
        ? chip("max rel", p.max_rel, true, null, `|B−A| / |${reference}|` +
               (p.zero_ref_diffs > 0 ? `, over the elements whose ${reference} is not 0` : "")) : "") +
      (p.zero_ref_diffs > 0
        // red only when the diff failed: a difference within atol at a zero reference is a pass
        ? chip(`rel n/a (${reference} = 0)`, p.zero_ref_diffs, false, p.allclose ? "" : "h5-diffbad",
               `Elements that differ where ${reference} is 0, so their relative difference is undefined`) : "") +
      (p.mean_abs != null ? chip("mean |Δ|", p.mean_abs, true) : "") +
      chip("failed", p.failed_elements, false,
        (typeof p.failed_elements === "number" && p.failed_elements > 0)
          ? "h5-diffbad" : "", `Elements outside atol + rtol × |${reference}|`) +
      (p.exact != null
        ? chip("exact", p.exact, false, null,
               "Exactly equal finite elements (|Δ| = 0)") : "") +
      acct("NaN", p.nan, "NaN elements per side; mismatch = NaN on one " +
        "side only") +
      acct("Inf", p.inf, "±Inf elements per side") +
      `</div>`;
    if (p.ulp != null && typeof p.ulp === "object") {
      html += `<div class="h5-ulp" title="Units-in-the-last-place error, on ` +
        `the true dtype grid" data-tip="help">` +
        (p.ulp.max != null ? chip("ulp max", p.ulp.max, false) : "") +
        (p.ulp.p99 != null ? chip("ulp p99", p.ulp.p99, false) : "") +
        `</div>`;
      if (p.ulp.histogram)
        html += histSvg(p.ulp.histogram, "ULP histogram" +
          (p.ulp.histogram.exact != null
            ? " (exact: " + p.ulp.histogram.exact + ")" : ""));
    } else if (p.ulp != null) {
      html += `<div class="h5-ulp">${chip("max ULP Δ", p.ulp, false, null,
        "Units-in-the-last-place error")}</div>`;
    } else if (p.ulp_unavailable) {
      html += `<div class="se-note h5-ulpwhy">` +
        `ulp unavailable: ${esc(String(p.ulp_unavailable))}</div>`;
    }
    const worst = Array.isArray(p.worst) ? p.worst : [];
    if (worst.length) {
      html += `<div class="h5-scroll"><table class="h5-tab-values h5-worst">` +
        `<thead><tr><th>index</th><th>A</th><th>B</th><th>|Δ|</th>` +
        `<th>rel</th></tr></thead><tbody>` +
        worst.map(w => {
          const [a, b] = worstValues(w, isF);
          return `<tr><td class="h5-idx">${idxStr(w.index, shape)}</td>` +
            `<td>${a}</td><td>${b}</td>` +
            // no relative difference against a zero reference or a NaN or infinity
            `<td>${fmtAny(w.abs, true)}</td><td>${w.rel == null ? "n/a" : fmtAny(w.rel, true)}</td></tr>`;
        }).join("") + `</tbody></table></div>`;
    }
    html += histSvg(p.abs_histogram, "|A−B| log histogram") + savedNote(p);
    out.innerHTML = html;
    if (window.AccView) {
      const accEl = document.createElement("div");
      accEl.className = "h5-accblock";
      out.appendChild(accEl);
      const show = (r) => {
        if (r && r.ok) AccView.render(accEl, { acc: r });
        else accEl.innerHTML = `<div class="se-note">accuracy visuals unavailable: ` +
          `${esc((r && r.error) || "?")}</div>` + keptNote(r);
        // the accuracy check reads its own datasets, so it says its own Saved outputs note
        if (r && r.saved_outputs && r.saved_outputs !== p.saved_outputs)
          accEl.insertAdjacentHTML("beforeend", savedNote(r));
      };
      if (acc) { show(acc); return; }
      accEl.innerHTML = `<div class="h5-empty">${KElapsed.wait("error scatter + heatmap…")}</div>`;
      api("h5_accuracy", diffAsk(file, DIFF.a, DIFF.b, true), v.signal).then(r => {
        if (!v.live() || !accEl.isConnected) return;
        show(r);
      });
    }
  }

  window.H5ViewDiff = {
    bind, shownChip, hexSaid, unflatten, idxStr, fmtAny, histSvg, fetchRaw,
    seedShape, shapeBoxHtml, wireShapeBox, heat, sliceAsk, sliceRows, renderSlice,
    paintSlice, heatClasses, gridTips, renderGrid, renderList, renderStats,
    paintStats, savedNote, keptNote, defaultDiffPair, fileTol, typedKey, diffTol,
    diffChoices, renderDiff, runDiff, diffKey, diffAsk, paintDiff,
    showing, markShown, markShapeNow: () => markShape(),
  };
})();
