"use strict";
// Find inside the SASS pane (docs/SASS_SEARCH.md). The listing is a windowed list (rowwin.js), so the browser's find
// sees only the painted rows: this searches the row data, marks painted matches (CSS Custom Highlight API) and scrolls
// through the window. The pure half runs in node (tests/js_sasssearch_logic.mjs).
(function () {
  // ------------------------------------------------------------ pure half
  const WORD = /\w/;
  const escRe = (s) => s.replace(/[.*+?^${}()|[\]\\\/-]/g, "\\$&");
  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

  // The scopes, in the order a row's matches are listed.
  const CODE = 0, ADDR = 1, SRC = 2;

  // A bad regex is an answer ({ok:false, error}), never a throw; an empty query is {ok:true, empty:true}.
  function compile(query, opts) {
    const o = opts || {};
    const q = String(query == null ? "" : query);
    if (!q) return { ok: true, empty: true, re: null, wholeWord: false };
    try {
      const re = new RegExp(o.regex ? q : escRe(q), o.caseSensitive ? "g" : "gi");
      return { ok: true, empty: false, re, wholeWord: !!o.wholeWord };
    } catch (e) {
      return { ok: false, empty: false, re: null, wholeWord: false,
               error: String((e && e.message) || e) };
    }
  }

  // A whole word needs a word-character boundary only on an edge that is itself a word character: R4 is not in R44.
  function wordEdgesOk(text, s, e) {
    if (WORD.test(text[s]) && s > 0 && WORD.test(text[s - 1])) return false;
    if (WORD.test(text[e - 1]) && e < text.length && WORD.test(text[e])) return false;
    return true;
  }

  // Every non-empty match in `text`, left to right, as [start, end) pairs.
  function findInText(text, M) {
    const out = [];
    if (text == null || !M || !M.ok || M.empty) return out;
    text = String(text);
    const re = M.re;
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(text)) !== null) {
      const s = m.index, e = s + m[0].length;
      if (e === s) { re.lastIndex = s + 1; continue; }            // empty: never loop
      if (M.wholeWord && !wordEdgesOk(text, s, e)) { re.lastIndex = s + 1; continue; }
      out.push([s, e]);
    }
    return out;
  }

  // text(i, scope) is a row's text or null. Matches append in row order, so an index stays stable while the scan runs:
  // parallel rows/starts/ends/scopes arrays, rowHit[i], next, done, total.
  function createScan(o) {
    const sc = {
      matcher: o.matcher, count: o.count | 0, scopeList: o.scopes || [CODE],
      text: o.text, next: 0, done: false,
      rows: [], starts: [], ends: [], scopes: [],
      rowHit: new Uint8Array(Math.max(0, o.count | 0)),
      get total() { return this.rows.length; },
      step(maxRows, deadline) {
        if (this.done) return true;
        const M = this.matcher;
        if (!M || !M.ok || M.empty) { this.done = true; return true; }
        const end = Math.min(this.count, this.next + Math.max(1, maxRows | 0));
        let n = 0;
        while (this.next < end) {
          const i = this.next++;
          for (const sp of this.scopeList) {
            const t = this.text(i, sp);
            if (t == null || t === "") continue;
            const ms = findInText(t, M);
            for (const [s, e] of ms) {
              this.rows.push(i); this.starts.push(s); this.ends.push(e); this.scopes.push(sp);
            }
            if (ms.length) this.rowHit[i] = 1;
          }
          if ((++n & 15) === 0 && now() >= deadline) break;
        }
        if (this.next >= this.count) this.done = true;
        return this.done;
      },
    };
    if (!o.matcher || !o.matcher.ok || o.matcher.empty) sc.done = true;
    return sc;
  }

  // The first match at or after row `row`; wraps to the first match unless
  // `noWrap`. -1 when there is none.
  function firstAtOrAfter(sc, row, noWrap) {
    const r = sc.rows;
    let lo = 0, hi = r.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (r[mid] >= row) hi = mid; else lo = mid + 1; }
    if (lo < r.length) return lo;
    return noWrap || !r.length ? -1 : 0;
  }

  // One step through n matches, wrapping; -1 when there are none.
  function stepIndex(i, n, dir) {
    if (!(n > 0)) return -1;
    if (i < 0) return dir < 0 ? n - 1 : 0;
    return (i + (dir < 0 ? -1 : 1) + n) % n;
  }

  const num = (n) => Number(n).toLocaleString("en-US");
  function countText(M, total, cur, done) {
    if (!M || M.empty) return "";
    if (!M.ok) return "Bad regex";
    if (!total) return done ? "No results" : "Searching…";
    return `${cur >= 0 ? num(cur + 1) : "–"} of ${num(total)}${done ? "" : "+"}`;
  }

  const API = { CODE, ADDR, SRC, compile, findInText, createScan, firstAtOrAfter, stepIndex, countText };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  if (typeof window === "undefined" || typeof document === "undefined") return;

  // ------------------------------------------------------------- DOM half
  const $ = (id) => document.getElementById(id);
  const SLICE_MS = 10;          // one scan slice's time budget
  const DEBOUNCE_MS = 90;       // typing settles before the scan starts

  // From app.js (setProvider).
  let P = { rows: () => [], key: () => "", srcText: () => "" };

  // One SASS pane, so one object; dropped (query included) when the subject changes.
  const S = {
    open: false, query: "", opts: { caseSensitive: false, regex: false, wholeWord: false },
    scopes: { code: true, addr: false, src: false },
    matcher: compile("", {}), scan: null, cur: -1, anchor: 0,
    rowsRef: null, flowRef: null, key: null, timer: 0, debounce: 0, scroll: false, prevFocus: null,
  };
  let bar = null;             // {wrap, root, input, count, ...}
  let lastDown = null, hoverPane = null;

  const paneEl = () => $("sassPane");
  const activeScopes = () => [S.scopes.code && CODE, S.scopes.addr && ADDR, S.scopes.src && SRC]
    .filter((x) => x !== false);
  const editing = () => { const p = paneEl(); return !!p && p.classList.contains("sass-editing"); };

  // The code text is what the row's .code cell shows, so the highlights line up. A label row shows `name:`, after its
  // author's own name for it when it has one (sassflow.js labelText).
  const labelText = (rows, label) =>
    (window.SassFlow && SassFlow.labelText ? SassFlow.labelText(rows, label) : label + ":");
  // The flow these rows are drawn with, or null while they wait for their first draw: the authors' names need it.
  const drawnFlow = (rows) => {
    const cur = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    return cur && cur.insns === rows ? cur.flow : null;
  };
  let ordMemo = null;         // [rows, ordinals]
  function ordinalOf(rows, i) {
    if (!ordMemo || ordMemo[0] !== rows) {
      let n = 0;
      ordMemo = [rows, Int32Array.from(rows, (r) => (r && r.label == null ? ++n : 0))];
    }
    return ordMemo[1][i];
  }
  function textFor(rows, i, scope) {
    const ins = rows[i];
    if (!ins) return null;
    if (scope === CODE)
      return ins.label != null ? labelText(rows, ins.label) : String(ins.sass != null ? ins.sass : (ins.text || ""));
    if (ins.label != null) return null;
    if (scope === ADDR) {
      const hex = window.Panes && Panes.hex ? Panes.hex(ins.addr || 0) : "0x" + (ins.addr || 0).toString(16);
      return hex + " #" + ordinalOf(rows, i);
    }
    return P.srcText(ins) || null;
  }

  // ----------------------------------------------------------- the scan
  function stopTimers() {
    if (S.timer) { clearTimeout(S.timer); S.timer = 0; }
    if (S.debounce) { clearTimeout(S.debounce); S.debounce = 0; }
  }

  // The first instruction row whose bottom is below the scrollport's top.
  function viewportRow() {
    const pre = $("sass"), box = window.Panes && pre ? Panes.scrollBoxOf(pre) : null;
    if (!pre || !box) return 0;
    // below the sticky lines (the pane header and the column header)
    const stick = $("sassColHead") || (paneEl() && paneEl().querySelector(":scope > h2"));
    const top = Math.max(box.getBoundingClientRect().top, stick ? stick.getBoundingClientRect().bottom : 0);
    // A label row has no data-i: count the labels up to the next instruction row.
    const rows = pre.querySelectorAll(".row:not(.sd-ref)");
    for (let k = 0; k < rows.length; k++) {
      if (rows[k].getBoundingClientRect().bottom <= top + 1) continue;
      for (let m = k; m < rows.length; m++)
        if (rows[m].dataset.i != null) return Math.max(0, +rows[m].dataset.i - (m - k));
      return 0;
    }
    return 0;
  }

  // quiet: a re-scan after a re-render keeps the place and does not scroll.
  function run(quiet) {
    stopTimers();
    const rows = P.rows() || [];
    S.rowsRef = rows; S.flowRef = drawnFlow(rows); S.key = P.key();
    S.matcher = compile(S.query, S.opts);
    const prev = quiet && S.scan && S.cur >= 0 ? S.scan.rows[S.cur] : null;
    S.scan = createScan({ matcher: S.matcher, count: rows.length, scopes: activeScopes(),
                          text: (i, sp) => textFor(rows, i, sp) });
    S.cur = -1;
    S.anchor = prev != null ? prev : viewportRow();
    S.scroll = !quiet;
    pump();
  }

  function chooseCurrent() {
    const sc = S.scan;
    if (S.cur >= 0 || !sc || !sc.total) return;
    const k = firstAtOrAfter(sc, S.anchor, true);
    if (k >= 0) S.cur = k;
    else if (sc.done) S.cur = 0;
    if (S.cur >= 0 && S.scroll) { S.scroll = false; reveal(); }
  }

  function pump() {
    S.timer = 0;
    const sc = S.scan;
    if (!sc) return;
    sc.step(1e9, now() + SLICE_MS);
    chooseCurrent();
    paintCount();
    paintMarks();
    if (!sc.done) S.timer = setTimeout(pump, 0);
  }

  // Finish the scan now (a navigation needs the whole list).
  function drain() {
    if (S.debounce) { clearTimeout(S.debounce); S.debounce = 0; run(false); }
    const sc = S.scan;
    if (!sc || sc.done) return;
    if (S.timer) { clearTimeout(S.timer); S.timer = 0; }
    sc.step(1e9, Infinity);
    chooseCurrent();
    paintCount();
  }

  function go(dir) {
    drain();
    const sc = S.scan;
    if (!sc || !sc.total) return;
    S.cur = S.cur < 0 && dir > 0 ? firstAtOrAfter(sc, S.anchor) : stepIndex(S.cur, sc.total, dir);
    reveal();
    paintCount();
    paintMarks();
  }

  // ------------------------------------------------------- scrolling to it
  function rowElOf(i, reveal_) {
    const pre = $("sass");
    if (!pre) return null;
    const W = window.RowWin && RowWin.of(pre);
    if (W && W.atRow) return W.atRow(i, reveal_);
    // the blocks view: cards of real rows, filled on demand
    if (reveal_ && window.Panes) Panes.rowFor(pre, i, true);
    const rows = P.rows();
    const el = pre.querySelector(`.row[data-i="${i}"]`);
    if (el || !rows[i] || rows[i].label == null) return el;
    // A label row sits just above the next instruction's row.
    let j = i + 1;
    while (rows[j] && rows[j].label != null) j++;
    let n = pre.querySelector(`.row[data-i="${j}"]`);
    for (let k = j - 1; n && k >= i; k--) {
      // past the diff's removed rows, and a column's rows with no SASS (a comment of its own)
      do n = n.previousElementSibling; while (n && (n.classList.contains("sd-ref") || n.classList.contains("sc-inert")));
      if (!n || !n.classList.contains("lp-label")) return null;
    }
    return n;
  }
  function reveal() {
    const sc = S.scan, pre = $("sass");
    if (!sc || S.cur < 0 || !pre) return;
    const i = sc.rows[S.cur];
    let el = rowElOf(i, true);
    if (!el) {
      // A match below the blocks view's cap lifts it, as "show all" would.
      const more = pre.querySelector('.lp-cap .lp-more[data-more="all"]');
      if (more) { more.click(); el = rowElOf(i, true); }
    }
    if (el) {
      // a collapsed block card hides its rows: open it the way a click does
      const card = el.closest(".sbcard.collapsed");
      const head = card && card.querySelector(".sbhead");
      if (head) head.click();
      if (window.Panes) Panes.scrollIntoBand(pre, [el]);
    }
    paintMarks();
  }

  // ----------------------------------------------------------- highlights
  const hasHL = typeof CSS !== "undefined" && CSS.highlights && typeof Highlight === "function";
  function clearMarks() {
    if (hasHL) { CSS.highlights.delete("sass-find"); CSS.highlights.delete("sass-find-cur"); }
    const pre = $("sass");
    if (pre) pre.querySelectorAll(".sfind-hit, .sfind-cur").forEach((r) => r.classList.remove("sfind-hit", "sfind-cur"));
  }

  // Ranges over the text nodes of `host` for [start, end) offsets of its text.
  function rangesIn(host, spans) {
    const nodes = [];
    const w = document.createTreeWalker(host, NodeFilter.SHOW_TEXT);
    for (let n = w.nextNode(), off = 0; n; n = w.nextNode()) { nodes.push([n, off]); off += n.data.length; }
    const at = (pos, end) => {
      for (let k = 0; k < nodes.length; k++) {
        const [n, off] = nodes[k], len = n.data.length;
        if (pos < off + len || (end && pos === off + len)) return [n, Math.max(0, pos - off)];
      }
      return null;
    };
    const out = [];
    for (const [s, e] of spans) {
      const a = at(s, false), b = at(e, true);
      if (!a || !b) continue;
      const r = document.createRange();
      r.setStart(a[0], a[1]); r.setEnd(b[0], b[1]);
      out.push(r);
    }
    return out;
  }

  // The painted rows only; after every window paint, scan slice and navigation.
  function paintMarks() {
    clearMarks();
    const sc = S.scan, pre = $("sass");
    if (!S.open || !sc || !S.matcher.ok || S.matcher.empty || !pre) return;
    const all = [], curR = [];
    let curRow = null, curEntry = null;
    if (S.cur >= 0 && S.cur < sc.total) {
      curEntry = { row: sc.rows[S.cur], scope: sc.scopes[S.cur] };
      let ord = 0;
      for (let k = S.cur - 1; k >= 0 && sc.rows[k] === curEntry.row; k--) if (sc.scopes[k] === curEntry.scope) ord++;
      curEntry.ord = ord;
      curRow = rowElOf(curEntry.row, false);
    }
    for (const row of pre.querySelectorAll(".row")) {
      if (row.classList.contains("sd-ref") || row.classList.contains("sf-bsep")) continue;
      const code = row.querySelector(":scope > .code");
      const i = row.dataset.i != null ? +row.dataset.i : -1;
      let hit = i >= 0 && sc.rowHit[i] === 1;
      if (S.scopes.code && code) {
        const ms = findInText(code.textContent, S.matcher);
        if (ms.length) {
          hit = true;
          if (hasHL) {
            const rs = rangesIn(code, ms);
            all.push(...rs);
            if (row === curRow && curEntry.scope === CODE && rs[curEntry.ord]) curR.push(rs[curEntry.ord]);
          }
        }
      }
      if (hit) row.classList.add("sfind-hit");
    }
    if (curRow) curRow.classList.add("sfind-cur");
    if (hasHL) {
      if (all.length) CSS.highlights.set("sass-find", new Highlight(...all));
      if (curR.length) CSS.highlights.set("sass-find-cur", new Highlight(...curR));
    }
  }

  // ------------------------------------------------------------- the bar
  const TIPS = {
    case: "Match case (Alt+C)", word: "Whole word (Alt+W)", regex: "Regular expression (Alt+R)",
    code: "Search the instruction text: opcode, operands and labels",
    addr: "Search addresses and instruction numbers",
    src: "Search the source line each instruction maps to (file:line and its text)",
  };
  function build() {
    if (bar) return bar;
    const pane = paneEl();
    if (!pane) return null;
    const wrap = document.createElement("div");
    wrap.className = "sfind-wrap"; wrap.id = "sassFindWrap"; wrap.hidden = true;
    // It works beside the pane's open ⋯ drawer (toolbar.js data-tb-keep).
    wrap.setAttribute("data-tb-keep", "");
    wrap.innerHTML =
      `<div class="sfind" id="sassFind" role="search" aria-label="Find in SASS" data-not-setting="a search in the listing" hidden>` +
      `<input type="text" id="sassFindQ" class="sfind-q" placeholder="Find in SASS" spellcheck="false" ` +
        `autocomplete="off" autocapitalize="off" aria-label="Find in SASS">` +
      `<button type="button" class="sfind-t" data-t="case" title="${TIPS.case}" aria-label="Match case" aria-pressed="false">Aa</button>` +
      `<button type="button" class="sfind-t" data-t="word" title="${TIPS.word}" aria-label="Whole word" aria-pressed="false"><u>ab</u></button>` +
      `<button type="button" class="sfind-t" data-t="regex" title="${TIPS.regex}" aria-label="Regular expression" aria-pressed="false">.*</button>` +
      `<span class="sfind-sep"></span>` +
      `<button type="button" class="sfind-s" data-s="code" title="${TIPS.code}" aria-pressed="true">code</button>` +
      `<button type="button" class="sfind-s" data-s="addr" title="${TIPS.addr}" aria-pressed="false">addr</button>` +
      `<button type="button" class="sfind-s" data-s="src" title="${TIPS.src}" aria-pressed="false">src</button>` +
      // the count, the arrows and close wrap as one: a narrow pane never leaves close alone on a row
      `<span class="sfind-nav"><span class="sfind-count" id="sassFindCount" role="status" aria-live="polite"></span>` +
      `<button type="button" class="sfind-b" data-b="prev" data-key-repeats title="Previous match (Shift+Enter)" aria-label="Previous match">&#8593;</button>` +
      `<button type="button" class="sfind-b" data-b="next" data-key-repeats title="Next match (Enter)" aria-label="Next match">&#8595;</button>` +
      `<button type="button" class="sfind-b" data-b="close" title="Close (Esc)" aria-label="Close find">&times;</button></span>` +
      `</div>`;
    // Its own row under the view strip, so it covers no row.
    const head = $("sassColHead"), listing = $("sass");
    const before = head && head.parentNode === pane ? head
      : (listing && listing.parentNode === pane ? listing : null);
    if (before) pane.insertBefore(wrap, before);
    else { const h2 = pane.querySelector(":scope > h2"); pane.insertBefore(wrap, h2 ? h2.nextSibling : pane.firstChild); }
    const root = wrap.firstElementChild;
    bar = { wrap, root, input: root.querySelector(".sfind-q"), count: root.querySelector(".sfind-count") };
    bar.input.addEventListener("input", () => {
      S.query = bar.input.value;
      if (S.debounce) clearTimeout(S.debounce);
      S.debounce = setTimeout(() => { S.debounce = 0; run(false); }, DEBOUNCE_MS);
    });
    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(() => place());
      ro.observe(wrap);
      // what sticks above it (the pane header wrapping onto a second line, the pinned settings drawer, a view strip
      // that wraps) moves its row; its own size does not change then
      for (let n = wrap.previousElementSibling; n; n = n.previousElementSibling) ro.observe(n);
    }
    // the header's height moves the strip's sticky top by style alone (toolbar.js --tb-head-h), which no observer sees
    pane.addEventListener("tb:head-height", place);
    root.addEventListener("keydown", onBarKey);
    root.addEventListener("click", (e) => {
      const t = e.target.closest("button");
      if (!t) return;
      // a key's press stays on the toggle, so Tab goes on from it; a pointer's goes back to typing
      if (t.dataset.t) toggleOpt(t.dataset.t, e.detail === 0);
      else if (t.dataset.s) toggleScope(t.dataset.s, e.detail === 0);
      else if (t.dataset.b === "next") go(1);
      else if (t.dataset.b === "prev") go(-1);
      else if (t.dataset.b === "close") {
        // The focus goes back to whatever opened the bar, as Escape does, except for a key's press when the header's
        // find button opened it: that button's next Enter would open the bar again (the focus rule), so the focus
        // rests on the column header under the bar instead.
        const fromBtn = e.detail === 0 && S.prevFocus && S.prevFocus.id === "sassFindBtn";
        close(!fromBtn);
        if (fromBtn) KFocus.rest($("sassColHead") || paneEl());
      }
    });
    return bar;
  }

  function paintCount() {
    if (!bar) return;
    const sc = S.scan, M = S.matcher;
    const txt = M && M.ok && !M.empty && S.debounce ? "" : countText(M, sc ? sc.total : 0, S.cur, sc ? sc.done : true);
    KElapsed.show(bar.count, txt, !!(sc && !sc.done && !sc.total));
    bar.count.title = M && !M.ok ? M.error : "";
    bar.root.classList.toggle("sfind-bad", !!(M && !M.ok));
    bar.root.classList.toggle("sfind-none", !!(M && M.ok && !M.empty && sc && sc.done && !sc.total));
    // the arrows rest while there is no match to step to; aria-disabled keeps a focused one focused
    const rest = !(M && M.ok && !M.empty && sc && sc.total);
    for (const b of bar.root.querySelectorAll('[data-b="prev"], [data-b="next"]')) {
      if (rest) b.setAttribute("aria-disabled", "true"); else b.removeAttribute("aria-disabled");
    }
  }
  function paintToggles() {
    if (!bar) return;
    const set = (sel, on) => bar.root.querySelectorAll(sel).forEach((b) => b.setAttribute("aria-pressed", String(!!on(b))));
    set(".sfind-t", (b) => ({ case: S.opts.caseSensitive, word: S.opts.wholeWord, regex: S.opts.regex })[b.dataset.t]);
    set(".sfind-s", (b) => S.scopes[b.dataset.s]);
  }
  function toggleOpt(k, stay) {
    const f = { case: "caseSensitive", word: "wholeWord", regex: "regex" }[k];
    S.opts[f] = !S.opts[f];
    paintToggles(); run(false);
    if (bar && !stay) bar.input.focus();
  }
  function toggleScope(k, stay) {
    const on = Object.values(S.scopes).filter(Boolean).length;
    if (S.scopes[k] && on === 1) return;           // one scope always stays on
    S.scopes[k] = !S.scopes[k];
    paintToggles(); run(false);
    if (bar && !stay) bar.input.focus();
  }

  function onBarKey(e) {
    const k = e.key;
    // Enter on a button of the bar presses that button (its click), as Space does: ↑ goes back and × closes
    if (k === "Enter" && e.target.closest("button")) {
      e.stopPropagation();
      return;
    }
    if (k === "Enter") { e.preventDefault(); e.stopPropagation(); go(e.shiftKey ? -1 : 1); return; }
    if (k === "Escape") { e.preventDefault(); e.stopPropagation(); close(true); return; }
    if (e.altKey && !e.ctrlKey && !e.metaKey) {
      const t = { KeyC: "case", KeyW: "word", KeyR: "regex" }[e.code];
      if (t) { e.preventDefault(); e.stopPropagation(); toggleOpt(t); }
    }
  }

  // Sticky under whatever sticks above it, measured, never assumed (sasscols.js stickTop). Its height goes to --sfind-h.
  function place() {
    if (!bar || !bar.wrap || bar.wrap.hidden) return;
    const wrap = bar.wrap;
    let top = 0;
    for (let n = wrap.previousElementSibling; n; n = n.previousElementSibling) {
      if (n.hidden) continue;
      const cs = getComputedStyle(n);
      if (cs.position !== "sticky" || cs.display === "none") continue;
      top = Math.max(top, (parseFloat(cs.top) || 0) + n.offsetHeight);
    }
    const px = Math.round(top) + "px";
    if (wrap.style.top !== px) wrap.style.top = px;
    const pane = paneEl();
    if (pane) pane.style.setProperty("--sfind-h", wrap.offsetHeight + "px");
    // the column header under it moves in the same frame, never a frame behind it
    if (window.SassCols && SassCols.stick) SassCols.stick();
    if (window.SassCols && SassCols.refresh) SassCols.refresh();
  }

  function open() {
    const b = build();
    if (!b || editing()) return false;
    const was = S.open;
    if (!was) S.prevFocus = document.activeElement && !b.root.contains(document.activeElement) ? document.activeElement : null;
    S.open = true;
    b.wrap.hidden = false;
    b.root.hidden = false;
    b.input.value = S.query;
    paintToggles();
    place();
    b.input.focus(); b.input.select();
    if (!was || S.rowsRef !== P.rows()) run(false); else { paintCount(); paintMarks(); }
    syncBtn();
    return true;
  }

  function close(restoreFocus) {
    stopTimers();
    S.open = false;
    if (bar) {
      bar.root.hidden = true; bar.wrap.hidden = true;
      const pane = paneEl();
      if (pane) pane.style.removeProperty("--sfind-h");
      if (window.SassCols && SassCols.refresh) SassCols.refresh();
    }
    clearMarks();
    if (restoreFocus) {
      const f = S.prevFocus, pre = $("sass");
      // A hidden opener (spilled into a closed drawer, or a row while the listing reloads) takes no focus.
      const shown = (e) => e && e.isConnected && e !== document.body && e.checkVisibility({ visibilityProperty: true });
      if (shown(f)) f.focus({ preventScroll: true });
      // #sass is the listing's one Tab stop: never take it away.
      else if (shown(pre)) { if (pre.tabIndex < 0) pre.tabIndex = 0; pre.focus({ preventScroll: true }); }
      // Neither shows (a reload hides the listing): the focus rests on the nearest shown place around it.
      else KFocus.rest(pre || paneEl());
    }
    S.prevFocus = null;
    syncBtn();
  }

  // The subject changed: nothing of the old search names anything now.
  function reset() {
    close(false);
    S.query = ""; S.scan = null; S.cur = -1; S.rowsRef = null; S.key = null;
    S.matcher = compile("", {});
    if (bar) { bar.input.value = ""; paintCount(); }
  }

  // ------------------------------------------------------------ the door
  function syncBtn() {
    const b = $("sassFindBtn");
    if (b) b.setAttribute("aria-pressed", String(S.open));
  }
  function mountButton() {
    const slot = $("sassFindSlot");
    if (!slot || slot.firstElementChild) return;
    slot.innerHTML = `<button type="button" class="ste-btn sfind-btn tb-icon" id="sassFindBtn" data-word="find" aria-pressed="false" data-tb-keep ` +
      `data-not-setting="opens the find bar" ` +
      `title="Find in the SASS listing (Ctrl/⌘+F)" aria-label="Find in SASS" data-tip="help">` +
      (window.KIcons ? KIcons.svg("search", { size: 13 }) : "find") + `</button>`;
    slot.firstElementChild.addEventListener("click", () => {
      if (editing()) { monacoFind(null); return; }       // the editor's own widget, as Ctrl/Cmd+F
      if (S.open) close(true); else open();
    });
  }

  // Focus inside the pane, else (focus on the body) the pane under the pointer, else the one last clicked.
  const paneIdOf = (el) => { const p = el && el.closest ? el.closest(".pane") : null; return p ? p.id : null; };
  function sassHasFocus(e) {
    const t = e.target instanceof Element ? e.target : null;
    const pane = paneEl();
    if (!pane || !pane.getClientRects().length) return false;   // hidden or not laid out
    if (t && pane.contains(t)) return true;
    // A focused field or button keeps its keys. #ksMain (the skip link's target) counts as the body.
    if (t && t !== document.body && t !== document.documentElement && t.id !== "ksMain") return false;
    return hoverPane ? hoverPane === "sassPane" : lastDown === "sassPane";
  }
  function isFindKey(e) {
    return (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && (e.code === "KeyF" || e.key === "f" || e.key === "F");
  }

  // Edit mode is Monaco, whose own find widget serves the same key.
  function monacoFind(e) {
    const mon = $("sassMon");
    // `e` is the key event, or null from the header button
    if (e && mon && e.target instanceof Element && mon.contains(e.target)) return;   // Monaco has it
    try {
      const eds = (window.monaco && monaco.editor.getEditors ? monaco.editor.getEditors() : [])
        .filter((x) => { const n = x.getContainerDomNode && x.getContainerDomNode(); return n && mon && mon.contains(n); });
      const ed = eds[eds.length - 1];
      if (!ed) return;
      if (e) { e.preventDefault(); e.stopPropagation(); }
      ed.focus();
      const a = ed.getAction && ed.getAction("actions.find");
      if (a) a.run();
    } catch (err) { /* no editor yet: leave the key to the browser */ }
  }

  function onDocKey(e) {
    if (isFindKey(e)) {
      if (!sassHasFocus(e)) return;
      if (editing()) { monacoFind(e); return; }
      if (open()) { e.preventDefault(); e.stopPropagation(); }
      return;
    }
    if (S.open && !editing() && (e.key === "F3" || ((e.ctrlKey || e.metaKey) && !e.altKey && e.code === "KeyG")) &&
        (sassHasFocus(e) || (bar && bar.root.contains(e.target)))) {
      e.preventDefault(); e.stopPropagation(); go(e.shiftKey ? -1 : 1);
    }
  }

  document.addEventListener("keydown", onDocKey, true);
  document.addEventListener("pointerdown", (e) => { lastDown = paneIdOf(e.target instanceof Element ? e.target : null); }, true);
  document.addEventListener("mouseover", (e) => { hoverPane = paneIdOf(e.target instanceof Element ? e.target : null); }, true);
  document.documentElement.addEventListener("mouseleave", () => { hoverPane = null; });

  // Fresh row nodes arrived (a scroll, a re-render): draw the matches on them.
  if (window.RowWin && RowWin.onPaint)
    RowWin.onPaint((host) => { if (S.open && host && host.id === "sass") paintMarks(); });

  // The same subject keeps the query and place; a new subject drops the search.
  function subjectChanged() {
    if (S.key != null && P.key() !== S.key) { reset(); return true; }
    return false;
  }
  function rendered() {
    if (subjectChanged()) return;
    if (!S.open) return;
    if (editing()) { close(false); return; }
    place();
    if (S.rowsRef !== P.rows() || S.flowRef !== drawnFlow(S.rowsRef)) run(true); else paintMarks();
  }
  document.addEventListener("kscope:subject", (e) => {
    const d = e && e.detail;
    if (d && d.phase === "prepare") return;
    if (S.key != null && P.key() !== S.key) reset();
  });
  // The edit toggle swaps the listing for Monaco without a render: the bar goes and stays closed.
  function watchEditing() {
    const pane = paneEl();
    if (!pane || pane.dataset.sfindWatch || !window.MutationObserver) return;
    pane.dataset.sfindWatch = "1";
    new MutationObserver(() => { if (S.open && editing()) close(false); })
      .observe(pane, { attributes: true, attributeFilter: ["class"] });
  }
  const init = () => { mountButton(); watchEditing(); };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();

  window.SassSearch = Object.assign({
    setProvider(p) { P = Object.assign({}, P, p); },
    open, close: () => close(true), rendered, subjectChanged, mountButton,
    next: () => go(1), prev: () => go(-1),
    state: () => ({
      open: S.open, query: S.query, opts: Object.assign({}, S.opts), scopes: Object.assign({}, S.scopes),
      pending: !!S.debounce, total: S.scan ? S.scan.total : 0, cur: S.cur, done: S.scan ? S.scan.done : true,
      curRow: S.scan && S.cur >= 0 ? S.scan.rows[S.cur] : null,
      error: S.matcher && !S.matcher.ok ? S.matcher.error : null,
    }),
  }, API);
})();
