"use strict";
// window.SassCols: the SASS pane's gutter columns, one registry and one header line (docs/SASS_COLUMNS.md). Every cell
// left of the SASS text is a column registered once (and a `side: "end"` column right of it, labelled where it says);
// sassflow.js rowHtml draws the cells of the columns that are on and have data, in the reader's order (sass.colOrder).
// The doc lists the register() fields, the ctx shape and the built-in columns (order: # 10, ctrl 20, live 30, bank 40,
// B in flight 50, wait 60, ncu 65, exec 66, pipe 90, lat 92, S/Y 95). No column goes between lat and S/Y.
(function () {
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const KS = () => (typeof window !== "undefined" && window.KSettings) || null;
  const hasSpec = (id) => { const k = KS(); return !!(k && k.spec && k.spec(id)); };

  const COLS = [];            // every column, sorted by order (stable)
  const BY = new Map();       // id -> column
  const SUBS = [];            // onChange listeners: cb(id)
  const DRAWN = [];           // onPlan listeners: cb(base | null), every listing drawn
  const LAID = [];            // onLayout listeners: cb(listing), each time the columns or the text's start move
  const LOCAL = new Map();    // visibility on a page with no settings store
  const WARNED = new Set();
  let VER = 0;

  function warnOnce(id, e) {
    if (WARNED.has(id)) return;
    WARNED.add(id);
    console.error("SassCols: column " + id + " failed; it is left out", e);
  }

  function settingOf(c) {
    const s = typeof c.setting === "function" ? c.setting() : c.setting;
    if (s == null) return null;
    return typeof s === "string" ? { id: s } : s;
  }
  function isOn(idOrCol) {
    const c = typeof idOrCol === "string" ? BY.get(idOrCol) : idOrCol;
    if (!c) return false;
    if (c.fixed) return true;
    const s = settingOf(c);
    if (!s || !hasSpec(s.id)) return LOCAL.has(c.id) ? LOCAL.get(c.id) : !!c.defaultOn;
    const v = KS().get(s.id);
    return s.on ? !!s.on(v) : !!v;
  }
  // Under ~720 px the instruction text is cut at the card's edge, so the lowest-value columns step aside without any
  // setting changing; asking for one back keeps it at any width (FORCE, per browser), and hiding it clears that.
  const NARROW_AT = { memory: 720, bank: 720, ncu: 720 };
  const FORCE_KEY = "ks.sass.colForce";
  const FORCE = new Set();
  try {
    const raw = typeof localStorage !== "undefined" ? localStorage.getItem(FORCE_KEY) : null;
    (JSON.parse(raw || "[]") || []).forEach((id) => { if (typeof id === "string") FORCE.add(id); });
  } catch (e) { /* no storage: the choice lasts the session */ }
  function saveForce() {
    try { localStorage.setItem(FORCE_KEY, JSON.stringify([...FORCE])); } catch (e) { /* session only */ }
  }
  // The pane's width as its resize observer last saw it (watchLayout): read live during a pass, it forced a layout
  // of the listing just drawn (87 ms on a megakernel's function switch). Live until the observer has run.
  let PANE_W = null;
  const paneW = () => {
    if (PANE_W != null) return PANE_W;
    const p = typeof document !== "undefined" && document.getElementById("sassPane");
    return p ? p.clientWidth : 0;
  };
  function narrowHidden(c, w) {
    if (!c || !c.narrowAt || FORCE.has(c.id)) return false;
    const px = w == null ? paneW() : w;
    return px > 0 && px < c.narrowAt;
  }

  // One KSettings write: the column's own key, or the layer setting a built-in column always had.
  function setOn(id, on) {
    const c = BY.get(id);
    if (!c || c.fixed) return false;
    const was = FORCE.has(c.id);
    if (on && narrowHidden(c)) FORCE.add(c.id);
    else if (!on) FORCE.delete(c.id);
    const forceMoved = was !== FORCE.has(c.id);
    if (forceMoved) saveForce();
    const s = settingOf(c);
    if (!s || !hasSpec(s.id)) { LOCAL.set(c.id, !!on); bump(c.id); return true; }
    const cur = KS().get(s.id);
    const nv = s.to ? s.to(!!on, cur) : !!on;
    const r = KS().set(s.id, nv);
    if (forceMoved && JSON.stringify(nv) === JSON.stringify(cur)) bump("narrow");
    return r;
  }
  const xid = (c) => "sass.col." + c.id + ".expanded";
  function isExpanded(id) {
    const c = BY.get(id);
    if (!c || !c.expanded) return false;
    return hasSpec(xid(c)) ? !!KS().get(xid(c)) : !!LOCAL.get(c.id + ".x");
  }
  function setExpanded(id, v) {
    const c = BY.get(id);
    if (!c || !c.expanded) return false;
    if (hasSpec(xid(c))) return KS().set(xid(c), !!v);
    LOCAL.set(c.id + ".x", !!v); bump(c.id); return true;
  }

  function bump(id) {
    VER++;
    SUBS.slice().forEach((cb) => { try { cb(id); } catch (e) { console.error("SassCols listener", e); } });
    schedule();
  }

  // Throws on a malformed definition: a column that cannot draw must fail where it is written, not in a row.
  function register(def) {
    if (!def || typeof def.id !== "string" || !/^[a-z][a-z0-9-]*$/.test(def.id))
      throw new Error("SassCols.register: id must match [a-z][a-z0-9-]*");
    if (typeof def.cell !== "function")
      throw new Error("SassCols.register: " + def.id + " needs cell(ctx)");
    const c = Object.assign({ label: def.id, title: "", order: 100, defaultOn: true,
                              align: "right", menu: true }, def);
    c.sel = c.sel || (".sc-" + c.id);
    // A column right of the SASS text has a label only when it says where the label starts (labelCh): its cells start at
    // another place in each block, and most painted rows have none to measure.
    if (c.side === "end" && typeof c.labelCh !== "function") c.headless = true;
    if (c.narrowAt == null && NARROW_AT[c.id]) c.narrowAt = NARROW_AT[c.id];
    const k = KS();
    if (c.setting == null && !c.fixed) {
      const sid = "sass.col." + c.id;
      if (k && k.define) {
        k.define({ id: sid, cat: "sass", group: "Layers", page: "index", type: "bool",
                   default: !!c.defaultOn,
                   label: "Column: " + c.label,
                   hint: c.hint || String(c.title || "").slice(0, 90),
                   help: c.title || "" });
      }
      c.setting = sid;
    }
    if (c.expanded && k && k.define)
      k.define({ id: xid(c), cat: "sass", group: "Layers", page: "index", type: "bool",
                 default: false, hidden: true, label: "Column " + c.label + ": expanded",
                 help: "The " + c.label + " column shows its details." });
    const watch = new Set(c.watch || []);
    const s0 = typeof c.setting === "function" ? null : settingOf(c);
    if (s0) watch.add(s0.id);
    if (c.expanded) watch.add(xid(c));
    // Turning the setting on while the pane is narrow counts as asking for it back (FORCE).
    if (c.narrowAt && s0 && k && k.on && hasSpec(s0.id)) {
      let was = isOn(c);
      k.on(s0.id, () => {
        const now = isOn(c);
        if (now && !was && narrowHidden(c)) { FORCE.add(c.id); saveForce(); bump("narrow"); }
        else if (!now && FORCE.delete(c.id)) saveForce();
        was = now;
      });
    }
    if (k && k.on) watch.forEach((sid) => { if (hasSpec(sid)) k.on(sid, () => bump(c.id)); });
    const old = BY.get(c.id);
    if (old) COLS.splice(COLS.indexOf(old), 1);
    BY.set(c.id, c);
    let at = COLS.findIndex((x) => x.order > c.order);
    if (at < 0) at = COLS.length;
    COLS.splice(at, 0, c);
    bump(c.id);
    return c;
  }

  // One KSettings text, menu ids comma-separated; "" is the registered order. A column the list does not name goes right
  // after its default neighbour. The diff mark and a column right of the text (side "end") never move, so the order names
  // neither, and a hidden one (hideEmpty) leaves no unseen place for a grip to move past.
  const ORDER_ID = "sass.colOrder";
  let ORDER_LOCAL = "";       // the order on a page with no settings store
  const listed = (c) => c.menu !== false;              // a row in the columns menu
  const movable = (c) => listed(c) && c.side !== "end";  // a place in the order
  function savedOrder() {
    const v = hasSpec(ORDER_ID) ? KS().get(ORDER_ID) : ORDER_LOCAL;
    return String(v || "").split(",").map((s) => s.trim()).filter(Boolean);
  }
  function arrange(cols, saved) {
    const by = new Map(cols.map((c) => [c.id, c]));
    const out = [], seen = new Set();
    for (const id of saved) {
      const c = by.get(id);
      if (c && movable(c) && !seen.has(id)) { out.push(c); seen.add(id); }
    }
    cols.forEach((c, k) => {
      if (seen.has(c.id)) return;
      let at = 0;
      for (let j = k - 1; j >= 0; j--) {
        const p = out.indexOf(cols[j]);
        if (p >= 0) { at = p + 1; break; }
      }
      out.splice(at, 0, c);
      seen.add(c.id);
    });
    // the columns right of the text come last, as they are drawn, whatever moved before them
    return out.filter((c) => c.side !== "end").concat(out.filter((c) => c.side === "end"));
  }
  let ORD = null, ORDKEY = "";
  function ordered() {
    const saved = savedOrder();
    const key = VER + "|" + saved.join(",");
    if (!ORD || ORDKEY !== key) { ORD = arrange(COLS, saved); ORDKEY = key; }
    return ORD;
  }
  const menuIds = (cols) => cols.filter(movable).map((c) => c.id);
  // The default order is saved as "", so a later-registered column still lands in its place.
  function setOrder(ids) {
    const full = menuIds(arrange(COLS, ids || [])).join(",");
    const v = full === menuIds(COLS).join(",") ? "" : full;
    if (hasSpec(ORDER_ID)) return KS().set(ORDER_ID, v);
    if (v !== ORDER_LOCAL) { ORDER_LOCAL = v; bump("order"); }
    return true;
  }
  function moveCol(id, delta) {
    const ids = menuIds(ordered()), i = ids.indexOf(id), j = i + delta;
    if (i < 0 || j < 0 || j >= ids.length) return false;
    ids.splice(i, 1);
    ids.splice(j, 0, id);
    return setOrder(ids);
  }
  const customOrder = () => menuIds(ordered()).join(",") !== menuIds(COLS).join(",");

  function avail(c, base) {
    if (!c.available) return true;
    try { return !!c.available(base.flow || null, base.opts || {}, base); }
    catch (e) { warnOnce(c.id, e); return false; }       // fail closed: no column
  }

  // A built-in column with a layer follows base.layers[layer] (the render's own snapshot); others follow their setting.
  // always columns draw a cell whatever the state. The array carries .x: Map(id -> expanded).
  function plan(base) {
    base = base || {};
    const out = [];
    out.x = new Map();
    const w = paneW();
    for (const c of ordered()) {
      let show;
      if (c.always) show = true;
      else {
        const L = base.layers;
        const on = (c.layer && L && c.layer in L) ? !!L[c.layer] : isOn(c);
        show = on && !narrowHidden(c, w) && avail(c, base);
      }
      if (!show) continue;
      out.push(c);
      if (c.expanded) out.x.set(c.id, isExpanded(c.id));
    }
    return out;
  }

  const blank = (c) => (c.blank ? c.blank()
    : `<span class="sc-cell sc-${c.id} sc-blank"></span>`);

  // The cells left of the SASS text; an end column's cell goes to ctx.endHtml, which rowHtml puts after the text.
  function cellsHtml(ctx, cols) {
    let h = "";
    ctx.endHtml = "";
    for (const c of cols) {
      ctx.expanded = cols.x ? !!cols.x.get(c.id) : false;
      let s;
      try { s = c.cell(ctx) || ""; }
      catch (e) { warnOnce(c.id, e); s = blank(c); }
      if (c.side === "end") ctx.endHtml += s; else h += s;
      if (c.rowClass) {
        try { const k = c.rowClass(ctx); if (k) ctx.rowCls = (ctx.rowCls || "") + " " + k; }
        catch (e) { warnOnce(c.id, e); }
      }
    }
    return h;
  }
  function refCellsHtml(ctx, cols) {
    let h = "";
    for (const c of cols) {
      if (c.side === "end") continue;          // nothing right of a reference row's text to keep in line
      ctx.expanded = cols.x ? !!cols.x.get(c.id) : false;
      try { h += c.refCell ? (c.refCell(ctx) || "") : blank(c); }
      catch (e) { warnOnce(c.id, e); h += blank(c); }
    }
    return h;
  }

  // Labels are placed over their cells by measuring a painted row, so CSS, fonts and the blocks view's card inset line up.
  let HEAD = null, LABELS = null, END = null, GHOSTS = null, BTN = null, TOOLS = null, PROBE = null;
  let MENU = null, POP = null, XBTN = null, HLSTYLE = null;
  let SHOWN = null;          // {cols, base} of the listing on screen
  let holdHeader = false;   // held rows keep their existing box after their flow is cleared
  let RAF = 0, RETRY = 0, SIG = "", SX = 0;    // SX: the pane's scrollLeft at the last layout
  let HOVER = null;          // id of the label under the pointer

  const listingEl = () => document.getElementById("sass");
  const paneEl = () => document.getElementById("sassPane");

  function mount() {
    if (HEAD || typeof document === "undefined") return HEAD;
    const listing = listingEl();
    if (!listing || !listing.parentNode) return null;
    HEAD = document.createElement("div");
    HEAD.id = "sassColHead";
    HEAD.className = "sc-head";
    HEAD.hidden = true;
    if (window.KHoverIntent) HEAD.dataset.hoverSurface = "";
    HEAD.innerHTML = `<div class="sc-labels"></div><span class="sc-chprobe" aria-hidden="true"></span>` +
      `<div class="sc-end"><span class="sc-ghosts"></span><span class="sc-tools"></span>` +
      `<button type="button" class="sc-btn" id="sassColBtn" aria-haspopup="dialog" aria-label="columns">` +
      `columns` + (window.KIcons ? KIcons.svg("chevron", { size: 11 }) : " ▾") + `</button></div>` +
      `<button type="button" class="sc-x" tabindex="-1" hidden>` +
      (window.KIcons ? KIcons.svg("close", { size: 10 }) : "×") + `</button>`;
    listing.parentNode.insertBefore(HEAD, listing);
    LABELS = HEAD.querySelector(".sc-labels");
    PROBE = HEAD.querySelector(".sc-chprobe");
    END = HEAD.querySelector(".sc-end");
    GHOSTS = HEAD.querySelector(".sc-ghosts");
    TOOLS = HEAD.querySelector(".sc-tools");
    BTN = HEAD.querySelector(".sc-btn");
    XBTN = HEAD.querySelector(".sc-x");
    wireHead();
    buildMenu();
    watchLayout();
    return HEAD;
  }

  function setPlan(cols, base, opts) {
    holdHeader = !cols && !!opts?.keepHeader && !!(SHOWN || holdHeader);
    SHOWN = cols ? { cols, base: base || {} } : null;
    mount();
    // The renderer supplies its plan before drawing rows. Reserve the header
    // now; measuring its labels in a later frame must not insert another row.
    syncPresence();
    applyLines();
    RETRY = 0;
    schedule();
    refillMenu();
    for (const cb of DRAWN.slice()) {
      try { cb(cols ? base || {} : null); } catch (e) { warnOnce("onPlan", e); }
    }
  }

  function schedule() {
    if (RAF || typeof requestAnimationFrame !== "function" || !HEAD) return;
    RAF = requestAnimationFrame(layout);
  }

  // The sum of whatever sticks above is measured, never assumed.
  function stickTop() {
    let top = 0;
    for (let n = HEAD.previousElementSibling; n; n = n.previousElementSibling) {
      if (n.hidden) continue;
      const cs = getComputedStyle(n);
      if (cs.position !== "sticky" || cs.display === "none") continue;
      top = Math.max(top, (parseFloat(cs.top) || 0) + n.offsetHeight);
    }
    const px = Math.round(top) + "px";
    if (HEAD.style.top !== px) HEAD.style.top = px;
    // The listing's minimum height and scroll inset use the stack's height in
    // the flow, including a wrapped view strip or the open search row: each
    // part's own height, unrounded. The sticky offsets above round, and the
    // strip sticks 1 px over the title's border, so they left a short
    // function's listing 1-2 px too tall and its pane scrolling.
    let above = 0;
    for (let n = HEAD; n; n = n.previousElementSibling) {
      if (n.hidden || !n.getClientRects().length) continue;
      const pos = getComputedStyle(n).position;
      if (pos !== "absolute" && pos !== "fixed") above += n.getBoundingClientRect().height;
    }
    const pane = paneEl(), bottom = above + "px";
    if (pane && pane.style.getPropertyValue("--sass-list-head") !== bottom) {
      pane.style.setProperty("--sass-list-head", bottom);
    }
  }

  // Where the line sticks, now: for what moves the rows above it (the find bar, sasssearch.js place).
  function stick() { if (HEAD && !HEAD.hidden) stickTop(); }

  function firstRow(listing) {
    for (const r of listing.querySelectorAll(".row[data-i]"))
      if (r.offsetParent !== null && r.offsetWidth > 0) return r;
    return null;
  }

  function editing() {
    const p = paneEl();
    return !!(p && p.classList.contains("sass-editing"));
  }

  function syncPresence() {
    const show = !!(SHOWN && listingEl() && !editing());
    const pane = paneEl();
    // Clearing the old flow invalidates its columns while a replacement waits.
    // Keep the hidden header's space until the new listing is ready to draw.
    const held = !!(pane && !editing() && (holdHeader ||
      (pane.classList.contains("sass-wait") && pane.classList.contains("sc-on"))));
    const present = show || held;
    if (HEAD && HEAD.hidden === present) HEAD.hidden = !present;
    if (pane) pane.classList.toggle("sc-on", present);
    return show;
  }

  let CODE_X = null;           // where the SASS text last started on the header line
  let END_LABELS = [];         // the labels right of it, as paintLabels last returned them
  function layout() {
    RAF = 0;
    if (!HEAD) return;
    const listing = listingEl();
    if (!syncPresence()) { SIG = ""; hideKey(); stopWatchingRows(); return; }
    if (listing.offsetParent === null) return;
    stickTop();
    overFoot();
    // As wide as whatever scrolls the pane sideways (the rows of a long instruction, a view strip of many ktime shards),
    // so the labels scroll with their cells and the end group can stick to the pane's right edge however far it is
    // scrolled. A part counts with its own box and with what spills out of it, unless it scrolls that itself (the
    // footer); the header's own width is not counted.
    let most = 0;
    const paneW = paneEl().clientWidth;
    for (const n of paneEl().children) {
      if (n === HEAD) continue;
      let w = n.offsetWidth;
      if (n.scrollWidth > n.clientWidth && getComputedStyle(n).overflowX === "visible") w = Math.max(w, n.scrollWidth);
      if (w > paneW) most = Math.max(most, w);
    }
    const wide = most ? most + "px" : "";
    if (HEAD.style.minWidth !== wide) HEAD.style.minWidth = wide;
    const width = paneEl().clientWidth, sx = paneEl().scrollLeft;
    const row = firstRow(listing);
    if (!row) {
      // Every block folded, or the blocks view still filling its cards over a few frames: no row to measure. A column
      // that is now off still takes its label with it, and the group fits the pane beside the labels that stand. The
      // next layout with a row paints every label again, so a label this cut or removed comes back.
      for (const el of [...LABELS.children])
        if (!SHOWN.cols.some((c) => c.id === el.dataset.col)) el.remove();
      END_LABELS = END_LABELS.filter((l) => l.el.isConnected);
      cutEndLabels(END_LABELS, placeEnd(CODE_X, width, END_LABELS, sx));
      SIG = "";
      watchForRows(listing);
      if (RETRY++ < 30) schedule();
      return;
    }
    RETRY = 0;
    stopWatchingRows();
    const left = HEAD.getBoundingClientRect().left;
    const boxes = [];
    for (const c of SHOWN.cols) {
      if (c.headless || c.side === "end") continue;
      let cell = null;
      try { cell = row.querySelector(":scope > " + c.sel); } catch (e) { cell = null; }
      if (!cell) continue;
      const r = cell.getBoundingClientRect();
      if (r.width < 1) continue;                 // drawn but hidden (pipe off)
      // The content box, so a right-aligned number ends where its values end.
      const cs = getComputedStyle(cell);
      const pl = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.borderLeftWidth) || 0);
      const pr = (parseFloat(cs.paddingRight) || 0) + (parseFloat(cs.borderRightWidth) || 0);
      boxes.push({ c, x: r.left - left + pl, w: Math.max(1, r.width - pl - pr) });
    }
    const code = row.querySelector(":scope > .code");
    const codeX = CODE_X = code ? code.getBoundingClientRect().left - left : null;
    const ends = code ? endBoxes(code, codeX) : [];
    const ghosts = ghostCols();
    // The lines between columns are measured and written only while sass.colLines is on: every row inherits
    // --sc-seps, so each write restyled the whole listing (149 ms of forced style per megakernel open).
    const lines = !!(hasSpec(LINES_ID) && KS().get(LINES_ID));
    const seps = lines ? sepXs(row, code) : null;
    const sig = JSON.stringify([boxes.map((b) => [b.c.id, Math.round(b.x * 2) / 2,
      Math.round(b.w * 2) / 2, labelHtml(b.c), flipOn(b.c)]), codeX,
      ghosts.map((c) => c.id), width, seps, toolsSig(),
      // unrounded: whether such a label still has its END_LABEL_MIN turns on a fraction of a pixel
      ends.map((b) => [b.c.id, b.x, labelHtml(b.c)])]);
    if (sig === SIG) {
      if (sx === SX) return;
      // A sideways scroll alone moves only the end group, the labels right of the text (scrolledEnd) and an open key,
      // unless it gives back the room of a label the group had removed: a paint per scroll frame cost every mark tag's
      // placement. What it sheds or removes may have held the focus, which then rests on the header (the focus rule).
      const focused = HEAD.contains(document.activeElement) ? document.activeElement : null;
      if (!END_LABELS.length || scrolledEnd(codeX, width, sx)) {
        SX = sx;
        placeKey();
        if (focused && (!focused.isConnected || !focused.getClientRects().length)) KFocus.rest(HEAD);
        return;
      }
    }
    SIG = sig;
    SX = sx;
    // A key press on a label or a "+column" button repaints both rows, which drops the focus to <body>.
    const was = document.activeElement;
    const keep = was && HEAD.contains(was) && was.dataset.col ? was.dataset.col : null;
    const keyWas = KEYCOL, fromLabel = !!(was && was.classList && was.classList.contains("sc-h"));
    if (lines) listing.style.setProperty("--sc-seps", sepImage(seps));
    else if (listing.style.getPropertyValue("--sc-seps")) listing.style.removeProperty("--sc-seps");
    END_LABELS = paintLabels(boxes, codeX, width, ends);
    const hov = HOVER ? LABELS.querySelector(`.sc-h[data-col="${HOVER}"]`) : null;
    if (hov) showX(hov);
    else { XBTN.hidden = true; if (!hov && HOVER) { HOVER = null; highlight(null); } }
    placeKey();
    GHOSTS.innerHTML = ghosts.map((c) =>
      `<button type="button" class="sc-ghost" data-col="${esc(c.id)}" ` +
      `title="Hidden column: click to show it" data-tip="help">+${esc(c.label)}</button>`).join("");
    cutEndLabels(END_LABELS, placeEnd(codeX, width, END_LABELS, sx));
    for (const cb of LAID.slice()) {
      try { cb(listing); } catch (e) { warnOnce("onLayout", e); }
    }
    if (keep && !HEAD.contains(document.activeElement)) {
      // the same column's label or, still hidden, its "+column" button; a shown column with no key or switch has no
      // stop, so the focus rests on the header row, never on another "+column" whose next Enter shows a column the
      // reader did not choose (the focus rule)
      const to = LABELS.querySelector(`.sc-h[data-col="${CSS.escape(keep)}"][tabindex="0"]`) ||
        GHOSTS.querySelector(`.sc-ghost[data-col="${CSS.escape(keep)}"]`);
      if (to && to.getClientRects().length) to.focus({ preventScroll: true }); else KFocus.rest(HEAD);
      // the focus comes back, not a key the reader had closed on that label (Escape, then a maximise or restore
      // repaints); a "+column" button has no key, so the label it shows keeps the key its focus opens
      if (!keyWas && fromLabel) hideKey();
    }
  }

  // Where the label of each column right of the text starts. The column says it in characters of the rows' text past
  // the text's start (labelCh), and one such character is measured on a hidden 100ch probe in the rows' font.
  let PROBE_FONT = "";
  function endBoxes(code, codeX) {
    const cols = SHOWN.cols.filter((c) => c.side === "end" && !c.headless);
    if (!cols.length) return [];
    const cs = getComputedStyle(code);
    const font = `${cs.fontStyle} ${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
    if (font !== PROBE_FONT) { PROBE.style.font = font; PROBE_FONT = font; }
    const ch = PROBE.getBoundingClientRect().width / 100;
    const out = [];
    for (const c of cols) {
      let n = null;
      try { n = c.labelCh(SHOWN.base.flow || null, SHOWN.base.opts || {}); } catch (e) { warnOnce(c.id, e); }
      if (typeof n === "number" && isFinite(n) && ch > 0) out.push({ c, x: codeX + n * ch });
    }
    return out;
  }
  // The labels as painted, the group placed for a new sideways scroll: false when a label the group removed gets its
  // room back, which only a paint brings back.
  function scrolledEnd(codeX, width, sx) {
    const limit = placeEnd(codeX, width, END_LABELS, sx);
    if (END_LABELS.some((l) => !l.el.isConnected && limit - 4 - l.x >= END_LABEL_MIN)) return false;
    cutEndLabels(END_LABELS.filter((l) => l.el.isConnected), limit);
    return true;
  }
  // With every block folded there is no row to measure, and in a short listing that keeps its minimum height a block
  // opening may neither resize the listing nor paint rows through RowWin, so the listing is watched until a row shows.
  // Only a card opening or rows arriving count: a hover or a selection on a folded megakernel's rows changes classes
  // too, and each layout here walks every row (firstRow).
  let ROWS_MO = null;
  function watchForRows(listing) {
    if (ROWS_MO || typeof MutationObserver !== "function") return;
    ROWS_MO = new MutationObserver((muts) => {
      if (muts.some((m) => m.type === "childList" || m.target.classList.contains("sbcard"))) schedule();
    });
    ROWS_MO.observe(listing, { childList: true, subtree: true, attributes: true, attributeFilter: ["class"] });
  }
  function stopWatchingRows() {
    if (ROWS_MO) { ROWS_MO.disconnect(); ROWS_MO = null; }
  }
  // The key of the column it is open on, beside that column's label as it now stands.
  function placeKey() {
    if (!KEYCOL) return;
    const k = LABELS.querySelector(`.sc-h[data-col="${KEYCOL}"]`);
    if (k) showKey(k); else hideKey();
  }
  // In a pane short enough for the footer to reach the header, the header stacks above it, so `columns` stays whole.
  // Only then: above the footer it also covers the pane divider's grip at the pane's edge. Never above a footer holding
  // the open SM Latency Model panel, whose grip and close button give the room back (sasscols.css).
  function overFoot() {
    const foot = paneEl().querySelector(":scope > .sass-foot");
    const over = !!foot && foot.getClientRects().length > 0 &&
      HEAD.getBoundingClientRect().bottom > foot.getBoundingClientRect().top + 0.5;
    if (HEAD.classList.contains("sc-over-foot") !== over) HEAD.classList.toggle("sc-over-foot", over);
  }
  // A label right of the text gives way to the end group: it is cut where the group starts, and left out when only a
  // few pixels remain (the columns menu still hides its column).
  const END_LABEL_MIN = 24;
  function cutEndLabels(labels, limit) {
    for (const l of labels) {
      const room = limit - 4 - l.x, hovered = HOVER === l.el.dataset.col;
      if (room < END_LABEL_MIN) {
        l.el.remove();
        if (hovered) { HOVER = null; XBTN.hidden = true; lightCol(null); }
        continue;
      }
      l.el.style.width = Math.min(l.nat, room).toFixed(1) + "px";
      l.el.classList.toggle("sc-clip", l.nat > room + 0.5);
      if (hovered) showX(l.el);          // its × again, beside the box it has now
    }
  }

  // Optional lines between columns (sass.colLines): one background image per row with a 1px stop mid-gap, so no column
  // moves and no row grows.
  const LINES_ID = "sass.colLines";
  function sepXs(row, code) {
    const rl = row.getBoundingClientRect().left, spans = [];
    for (const c of SHOWN.cols) {
      if (c.side === "end") continue;          // the lines part the columns left of the text
      let cell = null;
      try { cell = row.querySelector(":scope > " + c.sel); } catch (e) { cell = null; }
      const r = cell ? cell.getBoundingClientRect() : null;
      if (!r || r.width < 1) continue;
      const cs = getComputedStyle(cell);
      spans.push([r.left - rl + (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.borderLeftWidth) || 0),
                  r.right - rl - (parseFloat(cs.paddingRight) || 0) - (parseFloat(cs.borderRightWidth) || 0)]);
    }
    if (code && spans.length) spans.push([code.getBoundingClientRect().left - rl, Infinity]);
    spans.sort((a, b) => a[0] - b[0]);
    const xs = [];
    for (let k = 1; k < spans.length; k++) xs.push(Math.round((spans[k - 1][1] + spans[k][0]) / 2));
    return xs;
  }
  function sepImage(xs) {
    if (!xs.length) return "none";
    const stops = [];
    let at = 0;
    for (const x of xs) {
      stops.push(`transparent ${at}px ${x}px`, `var(--sc-sep) ${x}px ${x + 1}px`);
      at = x + 1;
    }
    stops.push(`transparent ${at}px`);
    return `linear-gradient(to right, ${stops.join(", ")})`;
  }
  function applyLines() {
    const L = listingEl();
    if (L) L.classList.toggle("sc-lines", !!(hasSpec(LINES_ID) && KS().get(LINES_ID)));
  }
  if (KS() && KS().on && hasSpec(LINES_ID)) KS().on(LINES_ID, applyLines);

  function flipOn(c) {
    if (c.flip) { try { return !!c.flip.get(); } catch (e) { return false; } }
    return c.expanded ? isExpanded(c.id) : false;
  }
  function labelHtml(c) {
    if (c.header) {
      try {
        const h = c.header({ col: c, expanded: isExpanded(c.id),
                             flow: SHOWN && SHOWN.base.flow, opts: SHOWN && SHOWN.base.opts });
        if (h != null) return String(h);
      } catch (e) { warnOnce(c.id, e); }
    }
    if (c.flip && c.flip.label) return esc(c.flip.label(flipOn(c)));
    return esc(c.label);
  }
  function labelTitle(c) {
    if (c.flip && c.flip.title) return c.flip.title(flipOn(c));
    if (c.expanded)
      return c.title + (isExpanded(c.id) ? " Click for the compact cell." : " Click for the details.");
    return c.title;
  }

  const hasKey = (c) => Array.isArray(c.parts) && c.parts.length > 0;

  // Paints every label and places those left of the text. Returns the labels right of it as [{el, x, nat}], which
  // cutEndLabels fits once the end group has its place.
  function paintLabels(boxes, codeX, width, ends) {
    LABELS.innerHTML = boxes.concat(ends).map((b) => {
      const c = b.c, act = !!(c.flip || c.expanded);
      const custom = !!c.header, keyed = hasKey(c), inner = labelHtml(c);
      // A keyed label's key replaces its tooltip (two popups would overlap). So does a custom header's own tip (the
      // marks column's error "!"): the label's title would show as the browser's bubble beside it.
      const tip = keyed || (custom && /\stitle="/.test(inner)) ? "" : labelTitle(c);
      return `<span class="sc-h sc-a-${esc(c.align)}${act ? " sc-act" : ""}${keyed ? " sc-keyed" : ""}` +
        `${custom ? " sc-custom" : ""}${flipOn(c) ? " sc-flipped" : ""}" data-col="${esc(c.id)}" ` +
        `style="left:${b.x.toFixed(1)}px;width:${custom && b.w != null ? b.w.toFixed(1) + "px" : "max-content"}"` +
        (tip ? ` title="${esc(tip)}" data-tip="help"` : "") +
        (keyed ? ` aria-describedby="sassColKey"` : "") +
        (act ? ` role="button"` : "") + (act || keyed ? ` tabindex="0"` : "") + `>` +
        `<span class="sc-t">${inner}</span>` +
        (c.short && !custom ? `<span class="sc-t2">${esc(c.short)}</span>` : "") + `</span>`;
    }).join("");
    // A label wider than its column may spill over empty neighbouring space, never over another label's text, nor past
    // the middle of the label box before it (where a pointer aims for that label), nor into the room just after
    // that label's text where its × goes (the columns fit their values since 2026-10-19, so a spill can reach that
    // far); one that still does not fit takes its short form, then an ellipsis. `floor` is how far left the next
    // label may start, less place()'s 6 px.
    let textEnd = -Infinity, mid = -Infinity, xEnd = -Infinity;
    const xw = xWidth();
    // the middle and the × room only stop a spill: a label never moves right of its own column for them
    const floor = (b) => Math.max(textEnd, Math.min(Math.max(mid - 3, xEnd), b.x - 6));
    const after = (k, end) => { const c = BY.get(els[k].dataset.col); xEnd = c && !c.fixed ? end + xw - 4 : -Infinity; };
    const all = [...LABELS.children], els = all.slice(0, boxes.length);
    // Read every width before writing any geometry: one layout.
    const nats = els.map((el) => el.getBoundingClientRect().width + 0.5);
    const endLabels = all.slice(boxes.length).map((el, k) =>
      ({ el, x: ends[k].x, nat: el.getBoundingClientRect().width + 0.5 }));
    const shorts = els.map((el) => {
      const s = el.querySelector(".sc-t2");
      return s ? s.getBoundingClientRect().width + 0.5 : 0;
    });
    // a custom label fills its column, so its natural width is its text's (`bank e+o` clipped at 85 % on the 57")
    const custom = els.map((el) => {
      const t = el.classList.contains("sc-custom") ? el.querySelector(".sc-t") : null;
      return t ? t.scrollWidth + 0.5 : 0;
    });
    // ...and where that text ends: the next label keeps its 6 px after the text, not after the box (the ⚑ glyph is
    // narrower than its column, and the box end put '#' 4 px right of its numbers)
    const lx = LABELS.getBoundingClientRect().left;
    const customEnd = els.map((el) => {
      const t = el.classList.contains("sc-custom") ? el.querySelector(".sc-t") : null;
      if (!t) return 0;
      const rg = document.createRange();
      rg.selectNodeContents(t);
      return rg.getBoundingClientRect().right - lx;
    });
    els.forEach((el, k) => {
      const b = boxes[k];
      if (el.classList.contains("sc-custom")) {
        const nextX = k + 1 < boxes.length ? boxes[k + 1].x : (codeX != null ? codeX : width);
        // wider than its column: it spills over empty neighbouring space like any other label
        const g = custom[k] > b.w + 0.5 ? place(b, custom[k], floor(b), nextX) : null;
        if (g) {
          el.style.left = g.lo.toFixed(1) + "px";
          el.style.width = (g.hi - g.lo).toFixed(1) + "px";
        }
        textEnd = g ? Math.max(g.end, b.x + b.w) : Math.min(b.x + b.w, customEnd[k] || b.x + b.w);
        mid = g ? (g.lo + g.hi) / 2 : b.x + b.w / 2;
        xEnd = -Infinity;                   // a custom label fills its column: its × goes outside it
        return;
      }
      const nextX = k + 1 < boxes.length ? boxes[k + 1].x
        : (codeX != null ? codeX : width);
      let g = place(b, nats[k], floor(b), nextX);
      if (g.clip && shorts[k] && shorts[k] < nats[k]) {
        g = place(b, shorts[k], floor(b), nextX);
        el.classList.add("sc-short");
      }
      el.style.left = g.lo.toFixed(1) + "px";
      el.style.width = (g.hi - g.lo).toFixed(1) + "px";
      el.classList.toggle("sc-clip", g.clip);
      textEnd = g.end;
      mid = (g.lo + g.hi) / 2;
      after(k, g.end);
    });
    roomForX(els, width);
    return endLabels;
  }

  const xWidth = () => XBTN.offsetWidth || parseFloat(getComputedStyle(XBTN).width) || 17;
  // the × button's clear rim around its circle (sasscols.css .sc-x)
  const xRim = () => parseFloat(getComputedStyle(XBTN).borderLeftWidth) || 0;
  // A label with no room for its × beside it gives up its box's far end for one when its text allows; otherwise no ×.
  function roomForX(els, width) {
    const w = xWidth(), o = LABELS.getBoundingClientRect().left;
    const box = els.map((el) => el.getBoundingClientRect());
    const txt = els.map((el) => (textOf(el) || el).getBoundingClientRect());
    const free = (x, k) => x >= 0 && x + w <= width &&
      !txt.some((t, j) => j !== k && x < t.right - o - 0.5 && x + w > t.left - o + 0.5);
    els.forEach((el, k) => {
      const c = BY.get(el.dataset.col);
      if (!c || c.fixed || el.classList.contains("sc-custom")) return;
      const lo = box[k].left - o, hi = box[k].right - o;
      if (free(lo - w, k) || free(hi, k)) return;
      if (c.align === "right") {
        if (lo + w > txt[k].left - o - 2 || !free(lo, k)) return;
        el.style.left = (lo + w).toFixed(1) + "px";
        el.style.width = (hi - lo - w).toFixed(1) + "px";
      } else {
        if (hi - w < txt[k].right - o + 2 || !free(hi - w, k)) return;
        el.style.width = (hi - w - lo).toFixed(1) + "px";
      }
    });
  }

  function place(b, nat, textEnd, nextX) {
    let lo, hi, end;
    if (b.c.align === "left") {
      lo = Math.max(b.x, textEnd + 6);
      hi = Math.max(b.x + b.w, Math.min(lo + nat, nextX - 4));
      end = Math.min(lo + nat, hi);
    } else if (b.c.align === "center") {
      lo = Math.max(b.x + Math.min(0, (b.w - nat) / 2), textEnd + 6);
      hi = Math.max(b.x + b.w, lo + nat);
      end = Math.min(lo + nat, hi);
    } else {
      lo = Math.max(Math.min(b.x, b.x + b.w - nat), textEnd + 6);
      hi = b.x + b.w;
      end = hi;
    }
    if (hi - lo < 4) hi = lo + 4;
    return { lo, hi, end, clip: nat > hi - lo + 0.5 };
  }

  const textOf = (el) => el.querySelector(el.classList.contains("sc-short") ? ".sc-t2" : ".sc-t");

  // `columns` always shows its whole word, because it is where a reader goes to change what the pane shows, so
  // everything else in the end group gives way to it, in this order: the tools' words, the tools (the menu and the
  // settings still reach what they do), the "+column" chips (the menu lists those columns too).
  const SHED = ["sc-tight", "sc-bare", "sc-lean"];
  // Sheds only what the group must to start at minX or later -> where it starts, or null when all of it is not enough.
  function shedTo(minX, width) {
    HEAD.classList.remove(...SHED);
    for (const k of [null, ...SHED]) {
      if (k) HEAD.classList.add(k);
      const x = width - END.offsetWidth - 6;
      if (x >= minX) return x;
    }
    return null;
  }
  // The group starts right of the code's start, and of the labels right of the text while shedding makes room for them.
  // Only a group with nothing left to shed cuts such a label (cutEndLabels), and one that would keep no label even so
  // sheds no more than the code needs. In a pane too narrow for that it takes a second line under the labels; that is
  // judged unscrolled, so a sideways scroll never moves the listing down a line. The group sticks to the pane's visible
  // right edge, at `sx` + `width` on the header line, so a label it covered unscrolled gets the room a sideways scroll
  // (something wider than the rows) leaves right of it. Only such a label makes a scroll lay the header out again
  // (watchLayout), so with none the group keeps what it sheds unscrolled, which fits right of the code at any scroll.
  // Returns where the group starts on the labels' line (the visible right edge when it has its own line).
  function placeEnd(codeX, width, labels, sx) {
    HEAD.classList.remove("sc-wrap");
    const minX = codeX != null ? codeX + 2 : 0, right = sx + width;
    if (shedTo(minX, width) == null) {
      HEAD.classList.add("sc-wrap");
      shedTo(0, width);
      return right;
    }
    if (!labels.length) return right;
    const seen = labels.filter((l) => l.x < right);
    const whole = Math.max(minX, ...seen.map((l) => l.x + l.nat + 6));
    const some = Math.max(minX, Math.min(...seen.map((l) => l.x + 4 + END_LABEL_MIN)));
    const x = shedTo(whole, right), least = right - END.offsetWidth - 6;
    return x ?? (least >= some ? least : shedTo(minX, right));
  }

  // which tools show (a tool hides by CSS: the blocks view, a known pipe catalog), whatever placeEnd made of them
  const toolsSig = () => (TOOLS ? [...TOOLS.children].map((t) => (getComputedStyle(t).display === "none" ? 0 : 1))
    .join("") : "");

  function narrowSig() {
    const w = paneW();
    return COLS.filter((c) => narrowHidden(c, w)).map((c) => c.id).join(",");
  }
  function ghostCols() {
    if (!SHOWN) return [];
    const w = paneW();        // one read for every column: each read was a forced layout
    return ordered().filter((c) => c.menu !== false && !c.fixed && normallyOn(c) &&
      (!isOn(c) || narrowHidden(c, w)) && avail(c, SHOWN.base));
  }
  // The state's current default (the ctrl gutter follows sass.diffCtrl in diff mode).
  function normallyOn(c) {
    const s = settingOf(c);
    if (s && hasSpec(s.id)) {
      const d = KS().spec(s.id).default;
      return s.on ? !!s.on(d) : !!d;
    }
    return !!c.defaultOn;
  }

  function highlight(id) {
    if (!HLSTYLE) {
      HLSTYLE = document.createElement("style");
      HLSTYLE.id = "scHlStyle";
      document.head.appendChild(HLSTYLE);
    }
    const c = id ? BY.get(id) : null;
    // a column right of the text tints its inert rows' cells too (the comments column's comment-only lines)
    const rows = c && c.side === "end" ? ".row" : ".row[data-i]";
    HLSTYLE.textContent = c ? `#sass ${rows} > ${c.sel} { background: var(--sc-col-hl); }` : "";
  }
  // The × sits outside the hovered label's box, flush against it: inside, it would take the pointer meant for the
  // label and its key, and blank space between would drop the hover. It never covers a label's text.
  function showX(el) {
    const c = el ? BY.get(el.dataset.col) : null;
    if (!c || c.fixed) { XBTN.hidden = true; return; }
    XBTN.hidden = false;
    XBTN.dataset.col = c.id;
    XBTN.title = "Hide the " + c.label + " column";
    XBTN.setAttribute("aria-label", "Hide the " + c.label + " column");
    const hr = HEAD.getBoundingClientRect(), lr = el.getBoundingClientRect();
    const w = xWidth(), rim = xRim();
    const before = lr.left - hr.left - w, after = lr.right - hr.left;
    const hits = (x, r) => x < r.right - hr.left - 0.5 && x + w > r.left - hr.left + 0.5;
    const others = [...LABELS.children].filter((o) => o !== el);
    // an end group on its own line under the labels (.sc-wrap) is in no label's way
    const clearOfEnd = (x) => HEAD.classList.contains("sc-wrap") || !hits(x, END.getBoundingClientRect());
    const fitsWith = (gap) => (x) => x >= 0 && x + w <= hr.width && clearOfEnd(x) &&
      !others.some((o) => { const r = (textOf(o) || o).getBoundingClientRect();
        return x + gap < r.right - hr.left - 0.5 && x + w - gap > r.left - hr.left + 0.5; });
    const clear = (x) => !others.some((o) => hits(x, o.getBoundingClientRect()));
    const order = c.align === "right" ? [after, before] : [before, after];
    // Short of room only (the bytes label sat between two labels 14 to 15 px apart, too close for the whole 17 px
    // box on either side, so it had no ×): the clear rim may lie over a neighbour's text, then the circle may sit
    // against the label itself, its near rim over the label's edge. The far rim then takes no pointer (clipped), so
    // the neighbour's text keeps its own hover.
    let ok = order.filter(fitsWith(0)), tight = false;
    if (!ok.length) { ok = order.filter(fitsWith(rim)); tight = ok.length > 0; }
    if (!ok.length) { ok = order.map((x) => (x === after ? x - rim : x + rim)).filter(fitsWith(rim)); tight = true; }
    const x = ok.find(clear) ?? ok[0];
    if (x == null) { XBTN.hidden = true; return; }
    XBTN.style.left = x.toFixed(2) + "px";
    const right = x >= lr.right - hr.left - rim - 0.5;
    XBTN.style.clipPath = tight ? (right ? `inset(0 ${rim}px 0 0)` : `inset(0 0 0 ${rim}px)`) : "";
  }

  // A packed cell (ctrl, S/Y) gets a key under its label while hovered or focused, one line per sub-field starting where
  // that sub-field sits; it follows ui.helpTips.
  let KEY = null, KEYCOL = null, KEYT = 0;
  const KEY_MS = 200;        // the title layer's opening delay (tooltips.js)
  // On the title layer's clock (tooltips.js latch): 200 ms cold, at once while warm. The latch applies only the label
  // last armed, so it needs no check of HOVER, which a "?" mode touch finds cleared (the pointer left the label for it).
  const KEYL = window.KTooltips && KTooltips.latch
    ? KTooltips.latch((el) => {
        if (el && el.isConnected) showKey(el); else hideKey();
      }, 0, { card: () => KEY })     // in "fade" it fades as a title's tip does
    : null;
  function helpOn() {
    const k = KS();
    return !(k && hasSpec("ui.helpTips") && k.get("ui.helpTips") === false);
  }
  function partXs(c) {
    const L = listingEl();
    if (!L) return null;
    for (const r of L.querySelectorAll(".row[data-i]")) {
      if (r.offsetParent === null) continue;
      let cell = null, subs = null;
      try {
        cell = r.querySelector(":scope > " + c.sel);
        subs = cell ? c.parts.map((p) => (p.sel ? cell.querySelector(":scope > " + p.sel) : null)) : null;
      } catch (e) { return null; }
      // a sub-cell the listing drops (sassflow.js fitColumns) has no box: null, and the key leaves it out
      if (subs && subs.every(Boolean)) return subs.map((s) => (s.getClientRects().length ? s.getBoundingClientRect().left : null));
    }
    return null;
  }
  function showKey(el) {
    const c = el ? BY.get(el.dataset.col) : null;
    if (!c || !hasKey(c) || !helpOn() || !HEAD || HEAD.hidden) { hideKey(); return; }
    clearTimeout(KEYT); KEYT = 0;
    if (!KEY) {
      KEY = document.createElement("div");
      KEY.id = "sassColKey";
      KEY.className = "sc-key";
      KEY.setAttribute("role", "tooltip");
      KEY.hidden = true;
      document.body.appendChild(KEY);
    }
    const xs = partXs(c);
    const on = xs ? xs.filter((x) => x != null) : [];
    const x0 = on.length ? Math.min(...on) : el.getBoundingClientRect().left;
    KEY.innerHTML = (c.keyTitle ? `<div class="sc-khead">${esc(c.keyTitle)}</div>` : "") +
      c.parts.filter((p, i) => !xs || xs[i] != null).map((p) => {
        const x = xs ? xs[c.parts.indexOf(p)] - x0 : 0;
        return `<div class="sc-kline" style="padding-left:${x.toFixed(1)}px">` +
          `<span class="sc-ksample ${esc(p.cls || "")}">${esc(p.sample || "")}</span>` +
          `<span class="sc-kname">${esc(p.name || "")}</span>` +
          `<span class="sc-ktext">${esc(p.text || "")}</span></div>`;
      }).join("");
    KEY.dataset.col = c.id;
    KEY.hidden = false;
    KEYCOL = c.id;
    // its lines start where their sub-fields sit in the rows; under the header (else above it), inside the window
    // (tooltips.js "inside the window")
    const cs = getComputedStyle(KEY);
    const inset = (parseFloat(cs.paddingLeft) || 0) + (parseFloat(cs.borderLeftWidth) || 0);
    const head = HEAD.getBoundingClientRect();
    if (window.KTooltips && KTooltips.fit) { KTooltips.fit(KEY, head, { left: x0 - inset, gap: 3 }); return; }
    KEY.style.left = (x0 - inset) + "px"; KEY.style.top = (head.bottom + 3) + "px";
  }
  // Closing the key closes its latch, so a hidden card never keeps the page warm.
  function hideKey() {
    if (KEYL && (KEYL.value != null || KEYL.pending)) KEYL.now();
    hideKeyNow();
  }
  function hideKeyNow() {
    clearTimeout(KEYT); KEYT = 0;
    KEYCOL = null;
    if (KEY && !KEY.hidden) KEY.hidden = true;
  }
  function armKey(el) {
    const c = el ? BY.get(el.dataset.col) : null;
    if (KEYL) { KEYL.set(c && hasKey(c) && helpOn() ? el : null); if (!KEYL.value) hideKeyNow(); return; }
    hideKey();
    if (!c || !hasKey(c)) return;
    const id = c.id;
    KEYT = setTimeout(() => {
      KEYT = 0;
      const now = HOVER === id && LABELS.querySelector(`.sc-h[data-col="${id}"]`);
      if (now) showKey(now);
    }, KEY_MS);
  }

  function act(el) {
    const c = el ? BY.get(el.dataset.col) : null;
    if (!c) return;
    if (c.flip) c.flip.set(!flipOn(c));
    else if (c.expanded) setExpanded(c.id, !isExpanded(c.id));
    schedule();
  }

  function lightCol(id, el) {
    const HI = window.KHoverIntent;
    if (id == null) { if (HI) HI.leave(); highlight(null); return; }
    const go = () => { if (HOVER === id) highlight(id); };
    if (!HI || HI.pass(el, go, "sccol")) go();
  }
  function wireHead() {
    HEAD.addEventListener("mouseover", (e) => {
      const el = e.target.closest(".sc-h");
      if (el) {
        if (HOVER !== el.dataset.col) { HOVER = el.dataset.col; lightCol(HOVER, el); armKey(el); }
        showX(el);
      } else if (!e.target.closest(".sc-x")) {
        if (HOVER) { HOVER = null; lightCol(null); }
        else if (window.KHoverIntent) KHoverIntent.leave();
        XBTN.hidden = true;
        armKey(null);
      }
    });
    HEAD.addEventListener("mouseleave", () => {
      HOVER = null; lightCol(null); XBTN.hidden = true; armKey(null);
      if (window.KHoverIntent) KHoverIntent.leave();
    });
    HEAD.addEventListener("focusin", (e) => {
      const el = e.target.closest && e.target.closest(".sc-h.sc-keyed");
      if (el) {
        showKey(el);
        if (KEYL && KEYL.value === el) KEYL.light(el);   // a hover lit it: the focus pins it, so it does not fade
      }
    });
    // the key the pointer is on stays ("fade": a press on it moved the focus away and pinned it)
    HEAD.addEventListener("focusout", () => { if (!HOVER && !(KEYL && KEYL.kept)) hideKey(); });
    HEAD.addEventListener("click", (e) => {
      const x = e.target.closest(".sc-x");
      if (x) { e.stopPropagation(); XBTN.hidden = true; highlight(null); setOn(x.dataset.col, false); return; }
      const g = e.target.closest(".sc-ghost");
      if (g) { e.stopPropagation(); setOn(g.dataset.col, true); return; }
      const h = e.target.closest(".sc-h.sc-act");
      if (h) { e.stopPropagation(); act(h); }
    });
    HEAD.addEventListener("keydown", (e) => {
      // the key is the topmost thing open: this Escape closes it, not the maximised pane or the pin (panes.js)
      if (e.key === "Escape" && KEYCOL) { e.stopPropagation(); hideKey(); return; }
      if (e.key !== "Enter" && e.key !== " ") return;
      const h = e.target.closest && e.target.closest(".sc-h.sc-act");
      if (h) { e.preventDefault(); act(h); }
    });
    HEAD.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      openMenu();
    });
  }

  function buildMenu() {
    MENU = document.createElement("div");
    MENU.className = "ks-pop sc-menu";
    MENU.id = "sassColMenu";
    MENU.setAttribute("role", "dialog");
    MENU.setAttribute("aria-label", "SASS columns");
    MENU.hidden = true;
    document.body.appendChild(MENU);
    const onOpen = () => fillMenu();
    if (window.KChrome && KChrome.pop) {
      POP = KChrome.pop(BTN, MENU, { align: "end", onOpen, focus: "input:not([disabled])" });
    } else {
      let open = false;
      POP = {
        isOpen: () => open,
        open() { open = true; MENU.hidden = false; onOpen(); const r = BTN.getBoundingClientRect();
                 MENU.style.left = Math.max(8, r.right - MENU.offsetWidth) + "px";
                 MENU.style.top = (r.bottom + 6) + "px"; BTN.setAttribute("aria-expanded", "true"); },
        close() { open = false; MENU.hidden = true; BTN.setAttribute("aria-expanded", "false"); },
        toggle() { if (open) POP.close(); else POP.open(); },
        place() {},
      };
      BTN.addEventListener("click", (e) => { e.preventDefault(); POP.toggle(); });
    }
    // The menu sits at the page's end, so Tab past its last control left the focus on <body> with the menu open: it
    // goes on to the first control after the columns button that takes the focus, as if the menu sat beside it
    // (KChrome.pop then closes it). A listing hidden while it waits on a build is skipped, as Tab itself skips it.
    const TABS = "button, input, select, a[href], [tabindex]";
    const tabs = (root, inMenu) => [...root.querySelectorAll(TABS)].filter((t) => t.tabIndex >= 0 && !t.disabled &&
      MENU.contains(t) === inMenu && getComputedStyle(t).visibility === "visible" &&
      (t.checkVisibility ? t.checkVisibility() : t.getClientRects().length > 0));
    MENU.addEventListener("keydown", (e) => {
      if (e.key !== "Tab" || e.shiftKey || e.defaultPrevented || e.target !== tabs(MENU, true).pop()) return;
      for (const t of tabs(document, false)) {
        if (!(BTN.compareDocumentPosition(t) & Node.DOCUMENT_POSITION_FOLLOWING)) continue;
        t.focus();
        if (document.activeElement === t) { e.preventDefault(); return; }
      }
    });
    MENU.addEventListener("change", (e) => {
      const cb = e.target.closest("input[data-col]");
      if (cb) setOn(cb.dataset.col, cb.checked);
    });
    MENU.addEventListener("click", (e) => {
      const b = e.target.closest("[data-sc-opt]");
      if (b) {
        const c = BY.get(b.dataset.col);
        if (c && c.options) {
          try { c.options.set(b.dataset.scOpt); } catch (err) { warnOnce(c.id, err); }
        } else if (c && c.expanded) setExpanded(c.id, b.dataset.scOpt === "expanded");
        fillMenu();
        return;
      }
      if (e.target.closest(".sc-mreset")) {
        setOrder([]);
        fillMenu();
        return;
      }
      const s = e.target.closest(".sc-msettings");
      if (s && window.KSettingsDialog) {
        POP.close();
        // the link just hid: Settings gives the focus back to what holds it now
        BTN.focus({ preventScroll: true });
        KSettingsDialog.open("sass", { group: "Layers" });
      }
    });
    wireGrips();
  }

  // Drag a row's grip, or focus it and press ↑ / ↓.
  let DRAG = null;           // {id, row, moved} while a grip is dragged
  let REFILL = false;        // a fill the drag held back
  function wireGrips() {
    MENU.addEventListener("pointerdown", (e) => {
      const g = e.target.closest(".sc-grip");
      if (!g || e.button !== 0) return;
      e.preventDefault();
      g.focus();
      DRAG = { id: g.dataset.col, row: g.closest(".sc-mrow"), moved: false };
      try { g.setPointerCapture(e.pointerId); } catch (err) { /* synthetic event */ }
      DRAG.row.classList.add("sc-drag");
      MENU.classList.add("sc-dragging");
    });
    MENU.addEventListener("pointermove", (e) => {
      if (!DRAG) return;
      for (const r of MENU.querySelectorAll(".sc-mrow[data-col]")) {
        if (r === DRAG.row) continue;
        const b = r.getBoundingClientRect();
        if (e.clientY < b.top || e.clientY >= b.bottom) continue;
        const up = !!(DRAG.row.compareDocumentPosition(r) & Node.DOCUMENT_POSITION_PRECEDING);
        if (up && e.clientY < b.top + b.height / 2) { r.before(DRAG.row); DRAG.moved = true; }
        else if (!up && e.clientY >= b.top + b.height / 2) { r.after(DRAG.row); DRAG.moved = true; }
        break;
      }
    });
    const drop = () => {
      if (!DRAG) return;
      const d = DRAG;
      DRAG = null;
      d.row.classList.remove("sc-drag");
      MENU.classList.remove("sc-dragging");
      if (d.moved) setOrder([...MENU.querySelectorAll(".sc-mrow[data-col]")].map((r) => r.dataset.col));
      if (d.moved || REFILL) { REFILL = false; fillMenu(); }
      const g = MENU.querySelector(`.sc-grip[data-col="${d.id}"]`);
      if (g) g.focus();
    };
    // Moving the dragged row drops the grip's pointer capture, so listen for the release on the window.
    addEventListener("pointerup", drop, true);
    addEventListener("pointercancel", drop, true);
    MENU.addEventListener("keydown", (e) => {
      const g = e.target.closest && e.target.closest(".sc-grip");
      if (!g || (e.key !== "ArrowUp" && e.key !== "ArrowDown")) return;
      e.preventDefault();
      if (moveCol(g.dataset.col, e.key === "ArrowUp" ? -1 : 1)) fillMenu();
    });
  }

  function openMenu() {
    mount();
    hideKey();
    if (POP && !POP.isOpen()) POP.open();
  }

  function optsOf(c) {
    if (c.options) {
      let cur = null;
      try { cur = c.options.get(); } catch (e) { cur = null; }
      return { cur, list: c.options.list || [] };
    }
    if (c.expanded)
      return { cur: isExpanded(c.id) ? "expanded" : "compact",
               list: [["compact", "compact"], ["expanded", "details"]] };
    return null;
  }

  // A selector for the menu control that holds the focus, or null when the focus is outside the menu.
  function focusKey() {
    const a = document.activeElement;
    if (!a || a === MENU || !MENU.contains(a)) return null;
    let k = a.tagName.toLowerCase() + (a.classList[0] ? "." + CSS.escape(a.classList[0]) : "");
    if (a.dataset.col) k += `[data-col="${CSS.escape(a.dataset.col)}"]`;
    if (a.dataset.scOpt) k += `[data-sc-opt="${CSS.escape(a.dataset.scOpt)}"]`;
    return k;
  }

  // An open menu says what its columns hold now: a drawn listing, a changed setting, or an answer that brought no data.
  function refillMenu() { if (POP && POP.isOpen()) fillMenu(); }
  function fillMenu() {
    if (!MENU) return;
    if (DRAG) { REFILL = true; return; }       // never rebuild a row under the pointer
    const base = SHOWN ? SHOWN.base : {};
    const grip = window.KIcons ? KIcons.svg("grip", { size: 12 }) : "⋮⋮";
    const w = paneW();
    // a hideEmpty column has no row in the menu unless the listing has its data (the comments column without commented
    // inline SASS)
    const rows = ordered().filter((c) => listed(c) && !(c.hideEmpty && !(SHOWN && avail(c, base)))).map((c) => {
      const narrow = isOn(c) && narrowHidden(c, w);
      const on = isOn(c) && !narrow, has = !SHOWN || avail(c, base);
      let why = "";
      if (narrow) why = "hidden: the pane is narrow (tick to keep it)";
      if (!has) {
        try { why = c.why ? c.why(base.flow || null, base.opts || {}, base) : ""; } catch (e) { why = ""; }
        why = why || "no data for this listing";
      }
      // a column's switch only while the column is drawn: a choice for a hidden or empty column changes nothing
      const o = on && has ? optsOf(c) : null;
      const seg = o && o.list.length
        ? `<span class="sc-seg" role="group" aria-label="${esc(c.label)} shows">` +
          o.list.map(([v, l, tip]) => `<button type="button" data-col="${esc(c.id)}" data-sc-opt="${esc(v)}" ` +
            (tip ? `title="${esc(tip)}" ` : "") +
            `aria-pressed="${String(o.cur) === String(v)}">${esc(l)}</button>`).join("") + `</span>`
        : "";
      // a note wraps where the menu is narrower than it, so a note must fit on one line; its title holds it too
      const note = narrow ? why : has ? (c.note || c.title) : why;
      // an end column stays right of the text wherever its row is, so it has no grip, only the grip's room
      const handle = c.side === "end"
        ? `<span class="sc-nogrip" aria-hidden="true"></span>`
        : `<button type="button" class="sc-grip" data-col="${esc(c.id)}" ` +
          `aria-label="Move the ${esc(c.label)} column (up and down arrow keys)" ` +
          `title="Drag to move the column; or focus it and press ↑ ↓">${grip}</button>`;
      return `<div class="sc-mrow${has ? "" : " sc-nodata"}" data-col="${esc(c.id)}">` + handle +
        `<label><input type="checkbox" data-col="${esc(c.id)}"${on ? " checked" : ""}` +
        `${c.fixed ? " disabled" : ""}><span class="sc-mname">${esc(c.label)}</span>` +
        `<span class="sc-mnote"${note ? ` title="${esc(note)}"` : ""}>${esc(note)}</span></label>${seg}</div>`;
    }).join("");
    const reset = customOrder() ? `<button type="button" class="sc-mreset" ` +
      `title="Put the columns back in their default order">Default order</button>` : "";
    const set = window.KSettingsDialog
      ? `<button type="button" class="sc-msettings">All layer settings</button>` : "";
    // a redraw keeps the focus on the same control (a tick by Space, a switch by Enter), else on the first grip
    const was = focusKey();
    MENU.innerHTML = `<div class="sc-mhead">Columns<span class="sc-mhint">drag to reorder</span></div>${rows}` +
      (set || reset ? `<div class="sc-mfoot">${set}${reset}</div>` : "");
    if (was) {
      const to = MENU.querySelector(was) || MENU.querySelector(".sc-grip");
      if (to) to.focus();                    // scrolled into the menu's view, as a moved grip or Default order needs
    }
    if (POP && POP.place) POP.place();
  }

  function watchLayout() {
    if (window.RowWin && RowWin.onPaint)
      RowWin.onPaint((host) => { if (host && host.id === "sass") schedule(); });
    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(() => schedule());
      ro.observe(listingEl());
      ro.observe(HEAD);
      // what sticks above the line (the pane header, the view strip): its height changing (a note arriving that wraps
      // the strip onto another row) moves where the line sticks, in this frame: a frame later drew it over the strip
      const above = new ResizeObserver(() => { stick(); schedule(); });
      for (let n = HEAD.previousElementSibling; n; n = n.previousElementSibling) above.observe(n);
    }
    addEventListener("resize", schedule);
    // A sideways scroll brings a label right of the text into view, or takes it out (placeEnd). It also finds a part
    // that grew wider than the header without a resize the observers see (a view strip's content overflowing its box),
    // which would leave the end group short of the pane's right end.
    const scroller = paneEl();
    let lastX = 0;
    if (scroller) scroller.addEventListener("scroll", () => {
      if (scroller.scrollLeft === lastX) return;
      lastX = scroller.scrollLeft;
      if ((SHOWN && SHOWN.cols.some((c) => c.side === "end")) || KEYCOL ||
          scroller.scrollWidth > HEAD.offsetWidth + 1) schedule();
    }, { passive: true });
    // Redraw only when the narrow set changes: a divider drag is not a redraw per frame.
    if (typeof ResizeObserver === "function" && paneEl()) {
      let last = narrowSig();
      new ResizeObserver((entries) => {
        // the entry's own size (the pane has no padding): no read of the layout another callback may have dirtied
        PANE_W = Math.round(entries[entries.length - 1].contentRect.width);
        const now = narrowSig();
        if (now === last) return;
        last = now;
        bump("narrow");
        // the header's ghost chips and menu notes in this same frame, as the columns are
        if (RAF) { cancelAnimationFrame(RAF); RAF = 0; }
        layout();
      }).observe(paneEl());
    }
    const k = KS();
    if (k && k.onAny)
      k.onAny((id) => { if (/^(sass|ui|ktime)\./.test(id)) { schedule(); refillMenu(); } });
    if (typeof MutationObserver === "function") {
      const pane = paneEl();
      if (pane) new MutationObserver(schedule).observe(pane,
        { attributes: true, attributeFilter: ["class", "hidden", "style"], subtree: false, childList: true });
      if (pane) [...pane.children].forEach((n) => {
        // the header's own attributes are this module's: a layout writes them, so it must not ask for another
        if (n !== listingEl() && n !== HEAD) new MutationObserver(schedule).observe(n,
          { attributes: true, attributeFilter: ["class", "hidden", "style"] });
      });
      new MutationObserver(schedule).observe(document.body,
        { attributes: true, attributeFilter: ["class"] });
    }
  }

  { const k = KS(); if (k && k.on && hasSpec(ORDER_ID)) k.on(ORDER_ID, () => bump("order")); }

  window.SassCols = {
    register, get: (id) => BY.get(id) || null, columns: () => COLS.slice(),
    isOn, setOn, narrowHidden: (id) => narrowHidden(BY.get(id)), isExpanded, setExpanded, settingOf: (id) => {
      const c = BY.get(id); return c ? settingOf(c) : null; },
    plan, cellsHtml, refCellsHtml, blank: (id) => { const c = BY.get(id); return c ? blank(c) : ""; },
    version: () => VER,
    onChange: (cb) => { SUBS.push(cb); return () => { const i = SUBS.indexOf(cb); if (i >= 0) SUBS.splice(i, 1); }; },
    onPlan: (cb) => { DRAWN.push(cb); return () => { const i = DRAWN.indexOf(cb); if (i >= 0) DRAWN.splice(i, 1); }; },
    // A bigger text or hex addresses move the rows' text in place, with no row painted again (sassmarks.js tags).
    onLayout: (cb) => { LAID.push(cb); return () => { const i = LAID.indexOf(cb); if (i >= 0) LAID.splice(i, 1); }; },
    setPlan, refresh: () => { SIG = ""; schedule(); }, stick, openMenu, refillMenu,
    order: () => ordered().map((c) => c.id), setOrder, moveCol, customOrder,
    closeMenu: () => { if (POP && POP.isOpen()) POP.close(); },
    // The slot left of `columns` where other modules put their controls (sassstats.js, sassblocks.js); null before the
    // first listing mounts the header.
    tools: () => { mount(); return TOOLS; },
    shown: () => (SHOWN ? SHOWN.cols.map((c) => c.id) : []),
  };
})();
