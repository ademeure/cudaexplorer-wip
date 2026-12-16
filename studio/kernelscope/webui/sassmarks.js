"use strict";
// The SASS pane's ⚑ column: Timeline marks, brackets, profiled sections and the SASS trace's rows recorded
// (docs/KTIME_PLAN.md D2.4-D2.5, docs/SASS_COLUMNS.md, docs/SASS_TRACE.md). The serve resolves every mark on the
// listing on screen (GET /api/ktime_marks); this draws the
// answer, writes pane marks (POST), and fires kscope:ktime-marks after a write or a re-anchor. Every read and write names
// the rows on screen by their own identity (sass_sha256 of their [addr, encoding] pairs, never taken from a reply), and
// a reply is drawn only when it is about that listing. A click on a cell never reaches the row.
(function () {
  const ID = "mark";
  const $ = (id) => document.getElementById(id);
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const hex = (a) => "0x" + Number(a || 0).toString(16);
  const pcNum = (pc) => (typeof pc === "number" ? pc
    : (typeof pc === "string" && /^0x[0-9a-f]+$/i.test(pc) ? parseInt(pc, 16) : null));
  const TIMED = new Set(["placed", "moved", "check"]);
  const NAME_MAX = 80;
  const RETRY_MS = 4000;
  const SCHEMA = "ktime_marks@1";           // the reply shape this page draws
  const words = (s) => String(s || "").replace(/_/g, " ");

  // A peeked patch, the original, else the active patch; app.js state is read by name at call time (it loads later).
  function subject() {
    // A provisional listing has no verified instruction addresses for timing marks.
    if (window.AppLive?.isPreVerify?.() || window.Boundary?.cudaOnlyReason?.(window.AppLive?.arch?.())) return null;
    const se = window.SassEdit && SassEdit.subject ? SassEdit.subject() : null;
    if (!se || !se.name || !se.live) return null;
    const fnEl = $("func");
    const fn = fnEl && fnEl.value;
    if (!fn) return null;
    let pid = 0, peek = false, prepatch = false, kept = null;
    try {
      /* global PATCH_PEEK, SASS_BINARY_VIEW, ACTIVE_SASS_TARGET, prePatchOnScreen */
      if (typeof PATCH_PEEK !== "undefined" && PATCH_PEEK) {
        pid = Number(PATCH_PEEK.patch_id) || 0; peek = true;
        if (PATCH_PEEK.patch_id == null) kept = PATCH_PEEK.listing;
      } else if (typeof prePatchOnScreen === "function" && prePatchOnScreen()) prepatch = true;
      else if (typeof SASS_BINARY_VIEW !== "undefined" && SASS_BINARY_VIEW === "original") pid = 0;
      else if (typeof ACTIVE_SASS_TARGET !== "undefined") pid = Number(ACTIVE_SASS_TARGET) || 0;
    } catch (e) { pid = 0; }
    return { name: se.name, fn, pid, peek, prepatch, kept };
  }
  const keyOf = (s) => (s ? [s.name, s.fn, s.pid, s.kept || ""].join("\u0001") : "");
  const curFlow = () => {
    const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    return c ? c.flow : null;
  };
  // AppLive's projection: on a patched kernel the active binary's record, not the compile record.
  function recordOf(s, flow) {
    try {
      const A = window.AppLive && AppLive.artifact ? AppLive.artifact() : null;
      /* global DATA */
      const data = A ? A.data : (typeof DATA !== "undefined" ? DATA : null);
      const F = data && data.functions ? data.functions[s.fn] : null;
      return F && flow && F.flow === flow && Array.isArray(F.split_insns) ? F : null;
    } catch (e) { return null; }
  }
  // The listing identity the serve computes too (serve/ncu_source.py sass_sha256). The full record, not the tail-trimmed
  // rows. null when a row has no encoding or the page cannot hash (WebCrypto needs https or localhost).
  async function sassSha(rows) {
    const pairs = [];
    for (const r of rows) {
      if (!r || r.label != null) continue;
      const ic = typeof r.ic === "string" ? r.ic.replace(/^0x/i, "").toLowerCase() : "";
      if (typeof r.addr !== "number" || !/^[0-9a-f]{1,32}$/.test(ic)) return null;
      pairs.push([r.addr, ic.padStart(32, "0")]);
    }
    const c = window.crypto && window.crypto.subtle;
    if (!pairs.length || !c) return null;
    const buf = await c.digest("SHA-256", new TextEncoder().encode(JSON.stringify(pairs)));
    return [...new Uint8Array(buf)].map((b) => b.toString(16).padStart(2, "0")).join("");
  }
  const IDS = new WeakMap();                // a record's rows -> Promise<sha | null>
  async function identify(s, flow) {
    const F = recordOf(s, flow);
    if (!F) return { sass: null, cubin: null, why: "the rows on screen are not this function's listing" };
    let p = IDS.get(F.split_insns);
    if (!p) { p = sassSha(F.split_insns).catch(() => null); IDS.set(F.split_insns, p); }
    const sass = await p;
    const ab = F.active_binary;
    const cubin = ab && typeof ab.cubin_sha256 === "string" && /^[0-9a-f]{64}$/.test(ab.cubin_sha256) &&
      Number(ab.patch_id) === s.pid ? ab.cubin_sha256 : null;
    if (sass) return { sass, cubin, why: "" };
    const why = !(window.crypto && window.crypto.subtle)
      ? "this page cannot check which listing its rows are (it needs https or localhost): marks are off"
      : "these rows carry no instruction encodings, so the serve cannot check they are its listing: rebuild the kernel to mark it";
    return { sass: null, cubin: null, why };
  }

  // S.dirty: another surface wrote marks while no listing was on screen, so the next one reads again. S.asks: the asks.
  const S = { key: "", flow: null, st: "none", ans: null, err: null, at: 0, ro: false,
              byPc: new Map(), spans: [], orphans: [], sha: new Map(), asks: Panes.latest(), noServe: false,
              id: null, dirty: false };

  function index(ans) {
    const by = new Map(), spans = [], orphans = [];
    const at = (pc) => {
      const n = pcNum(pc);
      if (n == null) return null;
      let v = by.get(n);
      if (!v) { v = { marks: [], rails: [], ghosts: [] }; by.set(n, v); }
      return v;
    };
    for (const e of (ans && ans.marks) || []) {
      if (TIMED.has(e.status) && e.kind === "mark") {
        const v = at(e.at);
        if (v) v.marks.push(e);
      } else if (TIMED.has(e.status) && e.kind === "bracket") {
        const a = pcNum(e.first), b = pcNum(e.last);
        if (a == null || b == null) continue;
        at(a).rails.push({ e, role: a === b ? "one" : "first" });
        if (b !== a) at(b).rails.push({ e, role: "last" });
        spans.push({ e, a, b });
      } else {
        orphans.push(e);
        if (e.source === "sass" && Array.isArray(e.candidates))
          for (const c of e.candidates.slice(0, 16)) { const v = at(c); if (v) v.ghosts.push(e); }
      }
    }
    S.byPc = by; S.spans = spans; S.orphans = orphans;
  }
  function railAt(addr) {
    for (const s of S.spans) if (addr > s.a && addr < s.b) return s.e;
    return null;
  }

  async function fetchList(s, id, signal) {
    const q = new URLSearchParams({ name: s.name, function: s.fn, patch_id: String(s.pid),
                                    sass_sha256: id.sass });   // other code on the serve refuses
    if (id.cubin) q.set("cubin_sha256", id.cubin);
    let resp;
    try { resp = await fetch("api/ktime_marks?" + q.toString(), { cache: "no-store", signal }); }
    catch (e) { return { ok: false, error: "the serve did not answer: " + e }; }
    let body = null;
    try { body = await resp.json(); } catch (e) { body = null; }
    if (resp.status === 404 && body && body.code === "unknown_endpoint")
      return { ok: false, code: "no_marks_serve", error: "this serve has no marks store" };
    return body || { ok: false, error: "HTTP " + resp.status + " with no JSON" };
  }

  // Another listing is on screen: an answer belongs only to the listing it was asked for, so nothing is drawn until this
  // listing's own answer comes, popovers about the last listing close, and an answer in flight is dropped (S.asks). e2e B6.
  function drop(key, flow) {
    const had = !!S.ans;
    S.asks.cancel();
    S.key = key; S.flow = flow; S.st = "none"; S.ans = null; S.err = null; S.id = null;
    index(null);
    closeMenu(); closeNamer(); cancelBracket();
    if (had) paintSource();
  }
  function aboutScreen() {
    const s = subject();
    return !!s && !s.prepatch && keyOf(s) === S.key && curFlow() === S.flow;
  }

  // The same listing asks again only when forced, when marks changed meanwhile, or to retry an error.
  function ask(flow, s, force) {
    if (S.noServe) return;
    const key = keyOf(s);
    const other = key !== S.key || flow !== S.flow;
    // a capture's kept cubin is no version of the kernel, so no mark can name it
    if (s.kept) { if (other) drop(key, flow); return; }
    const retry = S.st === "err" && Date.now() - S.at > RETRY_MS;
    if (!other && !force && !S.dirty && !retry) return;
    S.dirty = false;
    if (other) drop(key, flow);
    S.key = key; S.flow = flow; S.st = "wait"; S.at = Date.now(); S.ro = !!s.peek;
    const t = S.asks.begin();
    identify(s, flow).then((id) => {
      if (!t.live()) return;
      if (!id.sass) { take({ ok: false, code: "no_identity", error: id.why }, t, s, null); return; }
      return fetchList(s, id, t.signal).then((r) => take(r, t, s, id));
    });
  }

  // Another kernel, function, patch, code or schema would all put marks on the wrong rows.
  const short = (h) => (typeof h === "string" && h ? h.slice(0, 12) : String(h));
  function checkReply(r, s, id) {
    if (r.schema !== SCHEMA) return `a ${r.schema || "schemaless"} reply (this page reads ${SCHEMA})`;
    if (r.name !== s.name || r.function !== s.fn)
      return `the reply is about ${r.name} ${r.function}, not ${s.name} ${s.fn}`;
    const L = r.listing || {};
    if (Number(r.patch_id) !== s.pid || Number(L.patch_id) !== s.pid)
      return `the reply is about patch ${L.patch_id != null ? L.patch_id : r.patch_id}, not ${s.pid}`;
    if (!id || L.sass_sha256 !== id.sass)
      return `the reply is about SASS ${short(L.sass_sha256)}, not the rows on screen (${short(id && id.sass)})`;
    if (id.cubin && L.cubin_sha256 !== id.cubin)
      return `the reply is about cubin ${short(L.cubin_sha256)}, not the one on screen (${short(id.cubin)})`;
    return "";
  }

  function take(r, t, s, id) {
    if (!t.live()) return;                        // a newer ask replaced it
    S.at = Date.now();
    const bad = r && r.ok ? checkReply(r, s, id) : "";
    if (bad) r = { ok: false, code: "reply_mismatch", error: "marks not drawn: " + bad };
    if (r && r.ok) {
      S.st = "ok"; S.ans = r; S.err = null; S.id = id;
      index(r);
      const sha = r.listing && r.listing.cubin_sha256;
      // Another cubin for the same kernel: the marks re-anchored, so the Timeline re-reads its list.
      const k = s.name + "\u0001" + s.fn;
      const was = S.sha.get(k);
      S.sha.set(k, sha);
      if (was !== undefined && was !== sha) announce("reanchored");
    } else {
      if (r && r.code === "no_marks_serve") S.noServe = true;
      S.st = "err"; S.err = r || { error: "no answer" }; S.ans = null; S.id = null;
      index(null);
      if (!S.noServe) console.warn("[sassmarks]", r && r.code, r && r.error);
      if (r && r.code === "stale_listing") relist(s, id);
    }
    repaint();
    paintBanner();
    paintSource();
  }
  // stale_listing on a read: the rows on screen are not the active patch's. Refresh the active listing (app.js
  // refreshActiveSass), once per rows identity so a disagreeing serve cannot loop.
  let relisted = "";
  function relist(s, id) {
    if (!s || s.peek || s.prepatch) return;
    try {
      /* global ACTIVE_SASS_TARGET */
      if (typeof ACTIVE_SASS_TARGET !== "undefined" && Number(ACTIVE_SASS_TARGET) !== s.pid) return;
    } catch (e) { /* app.js not loaded */ }
    const mark = keyOf(s) + "\u0001" + ((id && id.sass) || "");
    if (relisted === mark) return;
    try {
      /* global INSASS_ACTIVE_LOADING */
      if (typeof INSASS_ACTIVE_LOADING !== "undefined" && INSASS_ACTIVE_LOADING) return;
    } catch (e) { /* app.js not loaded */ }
    const A = window.AppLive;
    if (!A || typeof A.refreshActiveSass !== "function") return;
    relisted = mark;
    Promise.resolve(A.refreshActiveSass({ name: s.name, force: true }))
      .catch((e) => console.warn("[sassmarks] relist", e));
  }
  function paintSource() {
    if (window.SrcIde && SrcIde.paintMarks) { try { SrcIde.paintMarks(); } catch (e) { /* no editor */ } }
  }

  function announce(why) {
    try {
      document.dispatchEvent(new CustomEvent("kscope:ktime-marks",
        { detail: { source: "sassmarks", why } }));
    } catch (e) { /* nothing listens */ }
  }
  document.addEventListener("kscope:ktime-marks", (ev) => {
    if (ev && ev.detail && ev.detail.source === "sassmarks") return;
    refresh();
  });
  function refresh() {
    const flow = curFlow(), s = subject();
    if (flow && s && !s.prepatch) { ask(flow, s, true); return; }
    S.dirty = true;                         // the next listing on screen reads again
    if (keyOf(s) !== S.key || flow !== S.flow) drop(keyOf(s), flow);
  }

  let RAF = 0;
  function repaint() {
    if (RAF) return;
    RAF = requestAnimationFrame(() => {
      RAF = 0;
      const pane = $("sassPane");
      if (pane && pane.classList.contains("sass-editing")) return;   // the next render
      try {
        if (typeof window.renderSass === "function") window.renderSass();
        else {
          const w = window.RowWin && RowWin.of($("sass"));
          if (w) w.invalidate();
          if (window.SassCols) SassCols.refresh();
        }
      } catch (e) { console.error("[sassmarks] repaint", e); }
      placeTags($("sass"));
    });
  }

  // A mark's tag sits after its row's text and ends at the pane's edge, cut with its whole text as its tip, hidden
  // when there is no room: a tag never widens the listing (e2e m5).
  function placeTags(host) {
    if (!host || host.id !== "sass") return;
    const tags = [...host.querySelectorAll(".sc-mark .mk-tag")];
    if (!tags.length) return;
    const at = tags.map((t) => {
      const row = t.closest(".row"), code = row && row.querySelector(".code");
      if (!code) return null;
      const rg = document.createRange();
      rg.selectNodeContents(code);
      const end = rg.getBoundingClientRect().right;
      const ch = parseFloat(getComputedStyle(code).fontSize) * 0.6 || 7;
      const left = Math.round(end - row.getBoundingClientRect().left + 2 * ch);
      return { left, room: Math.floor(row.clientWidth - left - ch / 2), ch };
    });
    tags.forEach((t, k) => {
      const a = at[k];
      if (!a) return;
      const fits = a.room >= 4 * a.ch;
      t.style.left = a.left + "px";
      t.style.maxWidth = fits ? `min(40ch, ${a.room}px)` : "0px";
      t.classList.toggle("mk-at", fits);
    });
    const cut = tags.map((t, k) => !!at[k] && t.classList.contains("mk-at")
      && t.scrollWidth > t.clientWidth + 1);
    tags.forEach((t, k) => {
      t.classList.toggle("mk-cut", cut[k]);
      if (cut[k]) t.setAttribute("title", t.textContent);
      else { t.removeAttribute("title"); t.removeAttribute("data-kstip"); }
    });
  }
  if (window.RowWin && RowWin.onPaint) RowWin.onPaint((host) => placeTags(host));
  if (window.SassCols && SassCols.onLayout) SassCols.onLayout((host) => placeTags(host));

  // A write whose listing left the screen is not sent: its pcs may be other rows now.
  async function post(op, mark, from) {
    const s = subject();
    if (!s) { toast("needs a live kernel on the CUDA Explorer serve"); return { ok: false }; }
    if (s.peek) { toast("a peeked listing is read-only: marks go on the active one"); return { ok: false }; }
    if (s.prepatch) { toast("the pre-pass rows are never timed: marks go on the patched listing"); return { ok: false }; }
    const moved = () => {
      toast("the listing changed since that row was picked: nothing was changed; pick the row again");
      return { ok: false, code: "listing_changed" };
    };
    const flow = curFlow();
    if (!flow || flow !== from) return moved();
    const id = await identify(s, flow);
    if (curFlow() !== from) return moved();
    if (!id.sass) { toast(id.why); return { ok: false, code: "no_identity" }; }
    const body = { name: s.name, function: s.fn, patch_id: s.pid, op, mark, sass_sha256: id.sass };
    if (id.cubin) body.cubin_sha256 = id.cubin;
    let r;
    try {
      const resp = await fetch("api/ktime_marks", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body) });
      r = await resp.json().catch(() => ({ ok: false, error: "HTTP " + resp.status + " with no JSON" }));
    } catch (e) { r = { ok: false, error: "the serve did not answer: " + e }; }
    if (r && r.ok) {
      // The reply is the new list, resolved on this listing.
      S.key = keyOf(s); S.flow = flow; S.ro = false; S.dirty = false;
      take(r, S.asks.begin(), s, id);
      if (S.st !== "ok") { toast(S.err.error); return S.err; }
      const notes = Array.isArray(r.notes) ? r.notes : [];
      if (notes.length) toast(notes.join("; "), true);
      announce(op);
    } else {
      toast((r && r.error) || "the marks store refused");
      if (r && r.code === "stale_listing") refresh();
    }
    return r;
  }

  // The Timeline's per-pc answer for the capture on screen; counts use Ktimeline.fmtCy or show no number.
  function measured(pc, name) {
    try {
      const K = window.Ktimeline;
      const v = K && typeof K.marksAt === "function" && typeof K.fmtCy === "function"
        ? K.marksAt(pc) : null;
      return Array.isArray(v) ? (v.find((x) => x && x.name === name) || null) : null;
    } catch (e) { return null; }
  }
  const cy = (v) => window.Ktimeline.fmtCy(v);
  function measuredWords(e, pc, short) {
    const m = measured(pc, e.name);
    if (!m) return "";
    if (m.timed === false || m.med == null) return short ? "not timed" : "not timed: " + (m.why || "no clock read fired");
    if (short) return cy(m.med) + " cy";
    return "median " + cy(m.med) + " cy " + (e.kind === "bracket" ? "span" : "after the warp's entry");
  }

  function srcWord(e) {
    const o = e.origin || {};
    const base = String(o.file || "").split("/").pop();
    if (e.source === "cuda") return base + ":" + o.line;
    if (e.source === "block") return "block " + o.block + " · " + base + ":" + o.line;
    return "";
  }
  // Tip lines wrap at TIP_COLS under their own indent: a wider line wrapped back to the tip's left edge.
  const TIP_COLS = 76;
  function wrapTip(text, hang) {
    const out = [];
    for (const line of String(text).split("\n")) {
      if (line.length <= TIP_COLS) { out.push(line); continue; }
      const lead = line.length - line.replace(/^ +/, "").length;
      const ind = " ".repeat(/^[⚑┌└◇] /.test(line) ? 2 : lead + (hang || 0));
      let cur = line.slice(0, lead), words = 0;
      for (const w of line.slice(lead).split(" ")) {
        if (words && cur.length + 1 + w.length > TIP_COLS) { out.push(cur); cur = ind + w; }
        else cur += (words ? " " : "") + w;
        words++;
      }
      out.push(cur);
    }
    return out.join("\n");
  }
  function entryLine(e, pc) {
    let s = (e.kind === "bracket" ? "┌ " : "⚑ ") + e.name + " — ";
    s += e.source === "sass" ? "this pane's " + e.kind
      : srcWord(e) + (e.source === "cuda" ? " (__mark__)" : e.kind === "bracket" ? " (.begin/.end)" : " (.mark)");
    if (e.kind === "bracket" && e.first) s += ", " + e.first + "–" + e.last;
    s += ", " + words(e.status);
    const m = measuredWords(e, pc, false);
    if (m) s += " · " + m;
    if (e.status === "check") s += "\n    check it: the menu's Confirm keeps it here";
    if (e.note) s += "\n    " + e.note;
    if (e.at_why || e.span_why) s += "\n    a capture will not time it here: " + (e.at_why || e.span_why);
    if (e.status === "moved" && e.was) s += "\n    moved from " + (Array.isArray(e.was) ? e.was.join("–") : e.was);
    return s;
  }

  // The capture's sections as [{lo, hi, text}], ends inclusive; an entry this column cannot place is not drawn (the
  // serve refuses it by name).
  function secRanges() {
    const L = window.LaunchPanel;
    const list = L && L.ktimeSections ? L.ktimeSections() : [];
    if (!list.length) return [];
    const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    const rows = [], labels = new Map();
    let pend = [];
    for (const ins of (c && c.insns) || []) {
      if (!ins) continue;
      if (ins.label != null) { pend.push(String(ins.label).replace(/:$/, "")); continue; }
      if (typeof ins.addr !== "number") continue;
      rows.push(ins.addr);
      for (const l of pend) labels.set(l, ins.addr);
      pend = [];
    }
    const end = (v) => {
      if (typeof v === "number") return rows[v];            // a 0-based row index
      const t = String(v == null ? "" : v).trim();
      if (/^0x[0-9a-f]+$/i.test(t)) { const a = parseInt(t, 16); return rows.includes(a) ? a : undefined; }
      const m = /^#(\d+)$/.exec(t);
      if (m) return rows[+m[1] - 1];
      return labels.get(t);
    };
    const out = [];
    for (const e of list) {
      let a, b, text;
      if (e && typeof e === "object" && !Array.isArray(e)) { a = e.first; b = e.last; text = a + "-" + b; }
      else if (Array.isArray(e)) { [a, b] = e; text = a + "-" + b; }
      else {
        text = String(e).trim();
        const parts = text.includes("..") ? text.split("..") : text.split("-");
        if (parts.length === 1) parts.push(parts[0]);
        [a, b] = parts;
      }
      const lo = end(a), hi = end(b);
      if (typeof lo === "number" && typeof hi === "number" && lo <= hi) out.push({ lo, hi, text });
    }
    return out.sort((x, y) => x.lo - y.lo);
  }
  // One resolution per paint: a listing paints many cells.
  let SECCACHE = null;
  function SECS() {
    const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    const L = window.LaunchPanel;
    const key = L && L.ktimeSectionsKey ? L.ktimeSectionsKey() : "";
    if (!SECCACHE || SECCACHE.key !== key || SECCACHE.c !== c) SECCACHE = { key, c, list: key ? secRanges() : [] };
    return SECCACHE.list;
  }
  function secAt(addr, secs) {
    for (let i = 0; i < secs.length; i++) if (addr >= secs[i].lo && addr <= secs[i].hi) return i;
    return -1;
  }
  // The SASS trace's rows recorded: the setting sasstrace.range, "lo-hi" or several "lo-hi, lo-hi", each [lo, hi) in
  // the original kernel's row numbering (the space a SASS pane selection scopes a capture in, SassSection.idxOf), and
  // the rows of the listing on screen each covers: {ranges, spans: [{range, lo, hi}], at: Map(addr -> "first" | "mid"
  // | "last" | "one")}, lo and hi as addresses. A setting that does not parse marks nothing, as its capture refuses
  // (LaunchRules.parseRowRanges).
  let TRACECACHE = null;
  function traceRangesOf(raw) {
    const parts = raw ? raw.split(",").map((t) => /^\s*(\d+)\s*-\s*(\d+)\s*$/.exec(t)) : [];
    return parts.every((m) => m && +m[1] < +m[2]) ? parts.map((m) => [+m[1], +m[2]]) : [];
  }
  function traceRows() {
    const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    const raw = window.KSettings ? String(KSettings.get("sasstrace.range") || "").trim() : "";
    if (TRACECACHE && TRACECACHE.c === c && TRACECACHE.raw === raw) return TRACECACHE;
    const ranges = traceRangesOf(raw), at = new Map();
    const spans = ranges.map((range) => {
      const rows = c && c.insns && window.SassSection ? SassSection.rowsOf(c.insns, range, c.M) : null;
      const addrs = rows ? c.insns.slice(rows[0], rows[1] + 1)
        .filter((ins) => ins && ins.label == null && typeof ins.addr === "number").map((ins) => ins.addr) : [];
      addrs.forEach((a, i) => at.set(a, addrs.length === 1 ? "one" : i === 0 ? "first"
        : i === addrs.length - 1 ? "last" : "mid"));
      return { range, lo: addrs[0], hi: addrs[addrs.length - 1] };
    });
    TRACECACHE = { c, raw, ranges, spans, at };
    return TRACECACHE;
  }
  // Writes the trace's ranges back to its setting, sorted, with overlapping or touching ones merged, as the serve
  // merges them; "" when written, else why not. An add that leaves more than the serve's 64 is refused; a removal
  // is always written, because it never leaves more ranges than the setting held.
  function setTraceRanges(ranges, adding) {
    const merged = [];
    for (const [lo, hi] of ranges.slice().sort((a, b) => a[0] - b[0])) {
      const last = merged[merged.length - 1];
      if (last && lo <= last[1]) last[1] = Math.max(last[1], hi);
      else merged.push([lo, hi]);
    }
    if (adding && merged.length > 64) return "the SASS trace records at most 64 ranges of rows: remove one first";
    KSettings.set("sasstrace.range", merged.map(([lo, hi]) => lo + "-" + hi).join(", "));
    return "";
  }
  // A row's index in the original kernel's numbering, or null for a row the original does not have.
  function originalIdx(addr) {
    const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    if (!c || !c.insns || !window.SassSection) return null;
    const i = c.insns.findIndex((ins) => ins && ins.label == null && ins.addr === addr);
    return i < 0 ? null : SassSection.idxOf(c.insns, i, c.M);
  }

  function cellOf(ctx) {
    const ins = ctx.ins;
    if (!ins || ctx.idx == null || ins.label != null || typeof ins.addr !== "number") return blank();
    const addr = ins.addr;
    const v = S.byPc.get(addr);
    const mid = !v || !v.rails.length ? railAt(addr) : null;
    let rail = "", flag = "", cls = "";
    const tags = [], lines = [];
    if (v) {
      if (v.rails.length) {
        rail = v.rails[0].role;
        cls += " mk-rail-on";
        if (v.rails.some((r) => r.e.span_why)) cls += " mk-rhollow";
        if (v.rails.every((r) => r.e.source !== "sass")) cls += " mk-rro";
        for (const r of v.rails) {
          lines.push(entryLine(r.e, pcNum(r.e.first)) + (r.role === "last" ? " (its last row)" : ""));
          if (r.role === "last") tags.push(r.e.name + " ┘");
          else {
            const m = measuredWords(r.e, addr, true);
            tags.push("┌ " + r.e.name + (m ? " · " + m : ""));
          }
        }
      }
      if (v.marks.length) {
        const chk = v.marks.some((m) => m.status === "check");
        const hollow = v.marks.every((m) => m.at_why);
        flag = hollow ? "◇" : "⚑";
        cls += " mk-has" + (chk ? " mk-chk" : "") + (hollow ? " mk-hollow" : "")
          + (v.marks.every((m) => m.source !== "sass") ? " mk-ro" : "");
        for (const m of v.marks) {
          lines.push(entryLine(m, addr));
          const mw = measuredWords(m, addr, true);
          const from = m.source === "sass" ? "" : " · " + srcWord(m).replace(/^block \d+ · /, "");
          tags.push(m.name + (m.status === "check" ? "?" : "") + from
            + (m.at_why ? " · not timed" : mw ? " · " + mw : ""));
        }
      } else if (v.ghosts.length) {
        flag = "◇"; cls += " mk-has mk-ghost";
        for (const g of v.ghosts) {
          lines.push("◇ " + g.name + " — this pane's " + g.kind + ", ambiguous: " + (g.why || "")
            + (g.confirmable ? "\n    the one copy left; the menu's Confirm places it here"
              : "\n    one of " + g.candidates.length + " candidate rows; the menu places it here"));
          tags.push(g.name + " ?");
        }
      }
    }
    if (mid) {
      rail = "mid"; cls += " mk-rail-on";
      if (mid.span_why) cls += " mk-rhollow";
      if (mid.source !== "sass") cls += " mk-rro";
    }
    if (OPEN && OPEN.addr === addr) { cls += " mk-open"; rail = OPEN.kind ? "" : "first"; }
    const secs = SECS();
    const si = secAt(addr, secs);
    let sec = "";
    if (si >= 0) {
      const g = secs[si];
      sec = g.lo === g.hi ? "one" : addr === g.lo ? "first" : addr === g.hi ? "last" : "mid";
      cls += " mk-sec";
    } else if (OPEN && OPEN.kind === "section" && OPEN.addr === addr) cls += " mk-sec";
    // the SASS trace's rows recorded: a bar on the cell's other edge, so a row can be in both
    const traced = traceRows().at.get(addr) || (OPEN && OPEN.kind === "trace" && OPEN.addr === addr ? "one" : "");
    if (traced) cls += " mk-trace";
    const live = S.st === "ok" && !S.ro;
    const tip = wrapTip(lines.join("\n") + (live && OPEN ? (lines.length ? "\n" : "")
      + (OPEN.kind ? "click: " + END_WORDS[OPEN.kind] : `click: end bracket "${OPEN.name}" at this row`) : ""));
    const tag = tags.length
      ? `<span class="mk-tag${cls.includes("mk-ro") || cls.includes("mk-rro") ? " mk-tag-ro" : ""}">${esc(tags.join("  "))}</span>` : "";
    return `<span class="sc-cell sc-mark${cls}" data-mk="${addr}"${sec ? ` data-sec="${sec}"` : ""}`
      + `${traced ? ` data-trace="${traced}"` : ""}${tip ? ` title="${esc(tip)}"` : ""}>`
      + `<span class="mk-r"${rail ? ` data-rail="${rail}"` : ""}></span><span class="mk-f">${flag}</span>${tag}</span>`;
  }
  const blank = () => '<span class="sc-cell sc-mark sc-blank"><span class="mk-r"></span><span class="mk-f"></span></span>';

  // Every listing drawn, with the column hidden too: the source's mark lines read this answer.
  if (window.SassCols && SassCols.onPlan) SassCols.onPlan((base) => {
    const flow = (base && base.flow) || null, s = subject();
    if (keyOf(s) === S.key && flow === S.flow) return;
    if (flow && s && !s.prepatch) ask(flow, s);
    else drop(keyOf(s), flow);
  });

  if (window.SassCols && SassCols.register) {
    SassCols.register({
      id: ID, label: "⚑", order: 7, defaultOn: true, align: "right",
      title: "Timeline marks: click marks or brackets; Alt+click: a quick mark. ▕: a Warp timeline section; a bar "
        + "on the right edge: the rows the SASS trace records",
      note: "Warp timeline marks and brackets (click a cell)",
      hint: "Warp timeline marks and brackets: a click on a row's cell marks it",
      sel: ".sc-mark",
      available(flow) {
        if (!flow || S.noServe) return false;
        const s = subject();
        if (!s || s.prepatch) {             // no marks here: none of the last listing's
          if (keyOf(s) !== S.key || flow !== S.flow) drop(keyOf(s), flow);
          return false;
        }
        ask(flow, s);
        return true;
      },
      why() {
        if (S.noServe) return "this serve has no marks store";
        const se = window.SassEdit && SassEdit.subject ? SassEdit.subject() : null;
        if (!se || !se.live) return "needs a live kernel on the CUDA Explorer serve";
        const s = subject();
        if (s && s.prepatch) return "an inline-SASS build's pre-pass rows are never timed: marks go on the patched listing";
        return "no function on screen";
      },
      // The column is 2.1ch: room for ⚑ or the lost-mark count, not both.
      header() {
        if (S.st === "err" && S.err)
          return `<span class="mk-hn mk-herr" title="${esc("marks: " + (S.err.error || "no answer"))}">!</span>`;
        const n = S.orphans.length;
        if (!n) return "⚑";
        const t = n + (n === 1 ? " mark is" : " marks are") + " not on this listing:\n"
          + S.orphans.slice(0, 12).map((e) => "  " + e.name + " (" + (e.source === "sass" ? "this pane" : srcWord(e))
            + ") — " + words(e.status) + ": " + (e.why || "")).join("\n")
          + (n > 12 ? /* not a wait: an action label, input hint or layout measurement. */ "\n  … " + (n - 12) + " more" : "")
          + "\nA lost pane mark: open any row's ⚑ menu to move it there.";
        return `<span class="mk-hn" title="${esc(wrapTip(t, 2))}">${n}</span>`;
      },
      cell: cellOf,
      refCell: () => blank(),
      blank,
    });
  }

  let MENU = null, NAMER = null, OPEN = null, BANNER = null, TOAST = null, TARGET = null;
  let POP_AT = null;                  // the row address the menu or name field is about
  function target(cell) {
    untarget();
    const row = cell && cell.closest ? cell.closest(".row") : null;
    if (row) { row.classList.add("mk-target"); TARGET = row; }
  }
  function untarget() { if (TARGET) { TARGET.classList.remove("mk-target"); TARGET = null; } }
  function closeMenu(refocus) {
    if (!MENU) return;
    MENU.remove(); MENU = null;
    if (!NAMER) untarget();
    if (refocus && refocus.isConnected && refocus.focus) refocus.focus({ preventScroll: true });
  }
  function closeNamer() { if (NAMER) { NAMER.remove(); NAMER = null; untarget(); } }
  function place(el, anchor) {
    if (window.Panes && Panes.placePop) { Panes.placePop(anchor, el, { align: "start", gap: 4 }); return; }
    const r = anchor.getBoundingClientRect();
    el.style.position = "fixed"; el.style.left = r.left + "px"; el.style.top = (r.bottom + 4) + "px";
  }
  function own(el) { el.addEventListener("click", (e) => e.stopPropagation()); return el; }
  function freeName(stem) {
    const taken = new Set(((S.ans && S.ans.marks) || []).map((e) => e.name));
    let k = 1;
    while (taken.has(stem + " " + k)) k++;
    return stem + " " + k;
  }
  function nameWhy(n) {
    if (!n) return "a name is 1-80 printable characters";
    if (n.length > NAME_MAX) return "at most " + NAME_MAX + " characters (" + n.length + " given)";
    if (/["\\]/.test(n)) return "no quote or backslash";
    if (/[\u0000-\u001f\u007f]/.test(n)) return "printable characters only";
    return "";
  }
  function rowNumOf(addr) {
    const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
    if (!c || !c.insns) return null;
    let n = 0;
    for (const ins of c.insns) {
      if (ins && ins.label == null) { n++; if (ins.addr === addr) return n; }
    }
    return null;
  }
  // A row reads as the # column shows it: its number by default, its hex address when the column is set to hex (the
  // opt-in). The API words (`at`, `first`, `last`, the section text) stay hex.
  const numbered = () => !!(window.KSettings && KSettings.get("sass.instructionNumbers"));
  // The rows' tips and the open banner were written in the old unit: say them again in the new one. The tips are
  // rewritten in place, because a render rebuilds the rows, and they read empty for a frame (test_sass_selection_ui).
  function retip() {
    const t = document.createElement("template");
    document.querySelectorAll("#sass .sc-mark[data-mk]").forEach((c) => {
      t.innerHTML = cellOf({ ins: { addr: Number(c.dataset.mk) }, idx: 0 });
      const tip = t.content.firstElementChild && t.content.firstElementChild.getAttribute("title");
      if (tip) c.setAttribute("title", tip); else c.removeAttribute("title");
    });
  }
  if (window.KSettings && KSettings.on) KSettings.on("sass.instructionNumbers", () => { paintBanner(); retip(); });
  const rowWord = (addr) => { const n = numbered() ? rowNumOf(addr) : null; return n != null ? "row " + n : hex(addr); };
  const spanWord = (lo, hi) => {
    const a = numbered() ? rowNumOf(lo) : null, b = a != null ? rowNumOf(hi) : null;
    return a != null && b != null ? "rows " + a + "–" + b : hex(lo) + "–" + hex(hi);
  };

  function menuItems(addr) {
    const from = curFlow();              // the listing the menu is about
    const v = S.byPc.get(addr) || { marks: [], rails: [], ghosts: [] };
    const it = [];
    const item = (label, run, note, tip) => it.push({ label, run, note, tip });
    const sep = () => { if (it.length && it[it.length - 1] !== "-") it.push("-"); };
    if (!S.ro) {
      item(/* not a wait: an action label, input hint or layout measurement. */ "Mark here…", () => namer(addr, "mark", null, from), "Alt+click");
      item(/* not a wait: an action label, input hint or layout measurement. */ "Begin bracket here…", () => namer(addr, "begin", null, from));
    }
    // The Warp timeline's sections and the SASS trace's rows, each set from here and run from here:
    // the menu says which tool a range is for, and starts that tool's run once one is set.
    const L = window.LaunchPanel, run = L && L.launch ? (verb) => L.launch(verb, { afterRun: "stay" }) : null;
    if (L && L.ktimeSectionAdd) {
      const secs = SECS(), si = secAt(addr, secs), n = secs.length + " section" + (secs.length === 1 ? "" : "s");
      sep();
      item(/* not a wait: an action label, input hint or layout measurement. */ "Warp timeline section from here…",
           () => beginSection(addr, from), "then the end row", MENU_TIPS.section);
      if (si >= 0) {
        const g = secs[si];
        item(`Remove the section ${spanWord(g.lo, g.hi)}`, () => { L.ktimeSectionRemove(g.text); repaint(); },
             "remove the section", MENU_TIPS.sectionRemove);
      }
      if (secs.length) {
        item("Warp timeline of the whole kernel", () => { L.ktimeSectionsClear(); repaint(); }, n,
             MENU_TIPS.sectionsClear);
        if (run) item("Capture Warp timeline", () => run("ktime"), n, MENU_TIPS.ktimeRun);
      }
    }
    const k = window.KSettings ? originalIdx(addr) : null;
    if (k != null) {
      const tr = traceRows();
      // a range's words: its rows on screen, or its 1-based rows of the original when none is on screen
      const words = (s) => s.lo != null ? spanWord(s.lo, s.hi) : "rows " + (s.range[0] + 1) + "–" + s.range[1] + " of the original";
      sep();
      item(/* not a wait: an action label, input hint or layout measurement. */ "SASS trace rows from here…",
           () => beginTrace(addr, from), "then the end row", MENU_TIPS.trace);
      // removes every range that holds this row, so a hand-typed overlap ("10-20, 15-30") leaves it untraced; as
      // each holds the row, together they are one run of rows, from the first one's start to the last one's end,
      // which the label names as a single range's label does (rows on screen, else rows of the original)
      const held = tr.ranges.flatMap(([lo, hi], i) => k >= lo && k < hi ? [i] : []);
      if (held.length) {
        const first = held.reduce((a, i) => tr.ranges[i][0] < tr.ranges[a][0] ? i : a);
        const last = held.reduce((a, i) => tr.ranges[i][1] > tr.ranges[a][1] ? i : a);
        const run = { range: [tr.ranges[first][0], tr.ranges[last][1]] };
        if (tr.spans[first].lo != null && tr.spans[last].hi != null)
          Object.assign(run, { lo: tr.spans[first].lo, hi: tr.spans[last].hi });
        item(`Remove the SASS trace's ${words(run)}`,
             () => setTraceRanges(tr.ranges.filter((_, i) => !held.includes(i)), false), "remove the rows",
             MENU_TIPS.traceRemove);
      }
      if (tr.raw) {          // a setting that does not parse is cleared here too, and its capture says why it refuses
        const now = !tr.ranges.length ? `"${tr.raw}"` : tr.ranges.length === 1 ? words(tr.spans[0])
          : tr.ranges.length + " ranges";
        item("SASS trace of every row", () => KSettings.set("sasstrace.range", ""), "now " + now, MENU_TIPS.traceClear);
        if (run) item("Capture SASS trace", () => run("sass_trace"), now, MENU_TIPS.traceRun);
      }
    }
    const seen = new Set();
    const here = [...v.marks, ...v.rails.map((r) => r.e)];
    for (const e of here) {
      if (seen.has(e.id)) continue;
      seen.add(e.id);
      sep();
      if (e.source === "sass" && !S.ro) {
        if (e.status === "check") item(`Confirm "${e.name}" here`, () => post("confirm", { id: e.id }, from), "re-anchored");
        item( `Rename "${e.name}"${/* not a wait: an action label, input hint or layout measurement. */ "…"}`, () => namer(addr, "rename", e, from));
        item(`Remove "${e.name}"`, () => post("remove", { id: e.id }, from));
      } else if (e.source !== "sass") {
        item(`Go to "${e.name}" in the source`, () => goSource(e), srcWord(e));
      }
      item(`Show "${e.name}" in the Warp timeline`, () => showInTimeline(e));
    }
    const lost = S.orphans.filter((e) => e.source === "sass" && !seen.has(e.id));
    lost.sort((a, b) => (v.ghosts.includes(b) ? 1 : 0) - (v.ghosts.includes(a) ? 1 : 0));
    if (lost.length && !S.ro) {
      sep();
      for (const e of lost.slice(0, 5)) {
        if (e.confirmable && v.ghosts.includes(e))
          item(e.kind === "bracket" ? `Confirm "${e.name}"` : `Confirm "${e.name}" here`,
               () => post("confirm", { id: e.id }, from), "the copy left");
        else if (e.kind === "bracket")
          item( `Begin "${e.name}" again here${/* not a wait: an action label, input hint or layout measurement. */ "…"}`, () => beginBracket(addr, e.name, e.id, from), words(e.status));
        else item(`Move "${e.name}" here`, () => post("move", { id: e.id, at: hex(addr) }, from), words(e.status));
      }
    }
    if (!it.length) it.push({ label: "Marks on a peeked listing are read-only", run: null, note: "" });
    return it;
  }

  function openMenu(cell, addr) {
    closeMenu(); closeNamer();
    const items = menuItems(addr);
    const m = own(document.createElement("div"));
    m.className = "ks-pop ks-menu mk-menu";
    m.setAttribute("role", "menu");
    m.setAttribute("aria-label", "Warp timeline marks, " + rowWord(addr));
    m.innerHTML = `<div class="mk-mhead">⚑ ${esc(rowWord(addr))}</div>`
      + items.map((x, i) => x === "-" ? '<div class="ks-mi-sep" role="separator"></div>'
        : `<button type="button" class="ks-mi${x.run ? "" : " ks-mi-dim"}" role="menuitem" data-i="${i}"${x.run ? "" : " disabled"}`
          + `${x.tip ? ` title="${esc(x.tip)}" data-tip="help"` : ""}>`
          + `<span class="mk-ml">${esc(x.label)}</span>${x.note ? `<span class="ks-mi-note">${esc(x.note)}</span>` : ""}</button>`).join("");
    m.addEventListener("click", (e) => {
      const b = e.target.closest("button[data-i]");
      if (!b) return;
      const x = items[+b.dataset.i];
      closeMenu();
      if (x && x.run) x.run();
    });
    m.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeMenu(cell); }
      else if (e.key === "Tab") { e.preventDefault(); }       // a menu keeps focus
    });
    if (window.KChrome && KChrome.menuKeys) KChrome.menuKeys(m);
    document.body.appendChild(m);
    MENU = m; POP_AT = addr;
    target(cell);
    place(m, cell);
    const first = m.querySelector("button[data-i]:not([disabled])");
    if (first) first.focus({ preventScroll: true });
  }

  function namer(addr, what, entry, from) {
    if (from === undefined) from = curFlow();
    closeNamer();
    const cell = cellEl(addr);
    const n = own(document.createElement("div"));
    n.className = "ks-pop mk-namer";
    n.setAttribute("role", "dialog");
    const lab = what === "rename" ? `Rename "${entry.name}"` : what === "begin" ? "Name the bracket" : "Name the mark";
    n.setAttribute("aria-label", lab + ", " + rowWord(addr));
    const init = what === "rename" ? entry.name : freeName(what === "begin" ? "bracket" : "mark");
    n.innerHTML = `<div class="mk-nt">${esc(lab)} <span class="mk-nw">${esc(rowWord(addr))}</span></div>`
      + `<input type="text" maxlength="${NAME_MAX}" spellcheck="false" autocomplete="off" aria-label="${esc(lab)}" value="${esc(init)}">`
      + `<div class="mk-nh">${what === "begin" ? "Enter, then click the end row's ⚑ cell" : "Enter saves"} · Esc cancels</div>`
      + '<div class="mk-ne" role="alert"></div>';
    const inp = n.querySelector("input"), err = n.querySelector(".mk-ne");
    const done = async () => {
      const name = inp.value.trim();
      const why = nameWhy(name);
      if (why) { err.textContent = why; return; }
      if (what === "begin") { closeNamer(); beginBracket(addr, name, null, from); return; }
      inp.disabled = true;
      const r = what === "rename" ? await post("rename", { id: entry.id, name }, from)
        : await post("add", { kind: "mark", name, at: hex(addr) }, from);
      if (r && r.ok) closeNamer();
      else if (NAMER === n) { inp.disabled = false; err.textContent = (r && r.error) || "refused"; inp.focus(); }
    };
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter") { e.preventDefault(); e.stopPropagation(); done(); }
      else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeNamer(); }
    });
    inp.addEventListener("input", () => {
      const v = inp.value.trim();
      err.textContent = v ? nameWhy(v) : "";
    });
    document.body.appendChild(n);
    NAMER = n; POP_AT = addr;
    target(cell);
    if (cell) place(n, cell);
    else { n.style.left = "40%"; n.style.top = "30%"; }
    inp.focus(); inp.select();
  }

  // The ⚑ menu's range items: a first sentence that says what each sets and for which tool, then when to use it.
  const MENU_TIPS = {
    section: "Sets a Warp timeline section: from this row to the end row you click next. Only rows inside a section "
      + "get wait clocks, so the capture adds less code; kernel entry and exit are always timed. The sections show "
      + "here as a green bar and in Capture settings › Sections.",
    sectionRemove: "Removes this Warp timeline section. Its rows get no wait clocks while other sections remain, "
      + "and the whole kernel is timed again once none does.",
    sectionsClear: "Removes every Warp timeline section, so the next capture times waits anywhere in the kernel.",
    ktimeRun: "Captures the Warp timeline now, with these sections and the rest of its capture settings.",
    trace: "Adds rows for the SASS trace to record: from this row to the end row you click next. It records every "
      + "destination write of those rows only, for less data and less ring wrapping. It is the setting Rows "
      + "recorded, shown here as a bar on the cell's right edge. Add several ranges to trace several blocks; "
      + "overlapping ones merge.",
    traceRemove: "Removes every range that holds this row from what the SASS trace records. Its other ranges stay.",
    traceClear: "Clears Rows recorded, every range of it, so the SASS trace records every row again.",
    traceRun: "Runs the SASS trace now, recording only the rows in the ranges set here.",
  };
  // What a click on a row's cell does while a range is open.
  const END_WORDS = { section: "end the Warp timeline section at this row", trace: "end the SASS trace's rows at this row" };

  // The launch pane writes a section into the capture's points.sections.
  function beginSection(addr, from) {
    OPEN = { kind: "section", addr, name: "Warp timeline section", id: null,
             from: from === undefined ? curFlow() : from };
    document.body.classList.add("mk-bracketing");
    paintBanner(); repaint();
  }
  // A range of rows the SASS trace records, added to its others (setting sasstrace.range, [lo, hi) in the original
  // kernel's numbering).
  function beginTrace(addr, from) {
    OPEN = { kind: "trace", addr, name: "SASS trace rows", id: null, from: from === undefined ? curFlow() : from };
    document.body.classList.add("mk-bracketing");
    paintBanner(); repaint();
  }
  function endTrace(addr) {
    const o = OPEN;
    OPEN = null;
    document.body.classList.remove("mk-bracketing");
    paintBanner();
    const a = originalIdx(o.addr), b = originalIdx(addr);
    if (o.from !== curFlow() || a == null) {
      toast("the listing changed since the rows began: begin them again");
    } else if (b == null) {
      toast(`${rowWord(addr)} is not a row of the original kernel, which the SASS trace numbers: pick another`);
      OPEN = o; document.body.classList.add("mk-bracketing"); paintBanner();
    } else {
      // a setting that does not parse is the reader's to fix, never silently replaced
      const tr = traceRows();
      const why = tr.raw && !tr.ranges.length
        ? `Rows recorded ("${tr.raw}") is not lo-hi ranges such as 120-140, 300-310: fix or clear it first`
        : setTraceRanges(tr.ranges.concat([[Math.min(a, b), Math.max(a, b) + 1]]), true);
      if (why) toast(why);
    }
    repaint();
  }
  function endSection(addr) {
    const o = OPEN;
    OPEN = null;
    document.body.classList.remove("mk-bracketing");
    paintBanner();
    if (o.from !== curFlow()) {
      toast("the listing changed since the section began: begin it again");
      repaint();
      return;
    }
    const lo = Math.min(o.addr, addr), hi = Math.max(o.addr, addr);
    const hit = SECS().find((g) => lo <= g.hi && g.lo <= hi);
    if (hit) {
      toast(`${spanWord(lo, hi)} overlaps the section ${spanWord(hit.lo, hit.hi)}: sections may not share a row`);
      OPEN = o; document.body.classList.add("mk-bracketing"); paintBanner();
      repaint();
      return;
    }
    const why = window.LaunchPanel.ktimeSectionAdd(hex(lo), hex(hi));
    if (why) toast(why);
    repaint();
  }

  function beginBracket(addr, name, id, from) {
    OPEN = { addr, name, id: id || null, from: from === undefined ? curFlow() : from };
    document.body.classList.add("mk-bracketing");
    paintBanner(); repaint();
  }
  async function endBracket(addr) {
    if (!OPEN) return;
    if (OPEN.kind === "section") { endSection(addr); return; }
    if (OPEN.kind === "trace") { endTrace(addr); return; }
    const o = OPEN;
    OPEN = null;
    document.body.classList.remove("mk-bracketing");
    paintBanner();
    if (o.from !== curFlow()) {
      toast("the listing changed since the bracket began: begin it again");
      repaint();
      return;
    }
    const first = hex(Math.min(o.addr, addr)), last = hex(Math.max(o.addr, addr));
    const r = o.id ? await post("move", { id: o.id, first, last }, o.from)
      : await post("add", { kind: "bracket", name: o.name, first, last }, o.from);
    // A refusal keeps the bracket open unless its listing is gone.
    if (!(r && r.ok) && r && r.code !== "listing_changed" && r.code !== "stale_listing" &&
        o.from === curFlow()) {
      OPEN = o; document.body.classList.add("mk-bracketing"); paintBanner();
    }
    repaint();
  }
  function cancelBracket() {
    if (!OPEN) return;
    OPEN = null;
    document.body.classList.remove("mk-bracketing");
    paintBanner(); repaint();
  }

  // An overlay, so no row moves while it shows.
  function paintBanner() {
    if (!OPEN) { if (BANNER) BANNER.hidden = true; return; }
    if (!BANNER) {
      BANNER = own(document.createElement("div"));
      BANNER.className = "mk-banner";
      BANNER.setAttribute("role", "status");
      BANNER.addEventListener("click", (e) => { if (e.target.closest("[data-mk-cancel]")) cancelBracket(); });
      document.body.appendChild(BANNER);
      addEventListener("resize", placeBanner);
    }
    BANNER.innerHTML = (OPEN.kind === "section"
      ? `<span class="mk-bg">▕</span> a <b>Warp timeline section</b> begins at ${esc(rowWord(OPEN.addr))}`
      : OPEN.kind === "trace" ? `<span class="mk-bg">▏</span> the <b>SASS trace's rows</b> begin at ${esc(rowWord(OPEN.addr))}`
      : `<span class="mk-bg">┌</span> bracket <b>${esc(OPEN.name)}</b> begins at ${esc(rowWord(OPEN.addr))}`)
      + ' · click the end row\'s ⚑ cell · Esc cancels <button type="button" class="mk-bx" data-mk-cancel>cancel</button>';
    BANNER.hidden = false;
    placeBanner();
  }
  function placeBanner() {
    const pane = $("sassPane");
    if (!BANNER || BANNER.hidden || !pane) return;
    const r = pane.getBoundingClientRect();
    const head = $("sassColHead");
    const hr = head && head.offsetParent ? head.getBoundingClientRect() : null;
    const top = hr && hr.bottom > r.top ? hr.bottom : r.top + 40;
    BANNER.style.left = Math.round(r.left + 10) + "px";
    BANNER.style.maxWidth = Math.max(160, Math.round(r.width - 20)) + "px";
    BANNER.style.top = Math.round(Math.max(0, top + 4)) + "px";
  }

  function toast(text, soft) {
    if (!TOAST) {
      TOAST = own(document.createElement("div"));
      TOAST.className = "mk-toast";
      TOAST.setAttribute("role", "alert");
      document.body.appendChild(TOAST);
    }
    TOAST.textContent = "marks: " + text;
    TOAST.classList.toggle("mk-toast-soft", !!soft);
    TOAST.hidden = false;
    const pane = $("sassPane");
    const r = pane ? pane.getBoundingClientRect() : { left: 8, top: 8 };
    TOAST.style.left = Math.round(r.left + 10) + "px";
    TOAST.style.top = Math.round(r.top + 44) + "px";
    clearTimeout(toast.t);
    toast.t = setTimeout(() => { if (TOAST) TOAST.hidden = true; }, soft ? 4000 : 7000);
  }

  function cellEl(addr) {
    const pre = $("sass");
    return pre ? pre.querySelector(`.sc-mark[data-mk="${addr}"]`) : null;
  }
  function goSource(e) {
    const o = e.origin || {};
    if (!(window.SrcIde && SrcIde.revealMarkLine)) return;
    if (SrcIde.revealMarkLine(o.file, o.line)) return;
    const f = SrcIde.markFile ? SrcIde.markFile(o.file) : null;
    toast(f ? `${f} cannot be opened in this page: the line was not opened`
      : `${o.file || "its file"}:${o.line} names no one file of this build: the line was not opened`, true);
  }
  function showInTimeline(e) {
    const pc = e.kind === "bracket" ? e.first : e.at;
    try {
      if (window.OutputPane && OutputPane.selectTab) OutputPane.selectTab("ktime");
      else { const tab = document.querySelector("button.op-tab-ktime"); if (tab) tab.click(); }
    } catch (err) { /* no output pane */ }
    try {
      document.dispatchEvent(new CustomEvent("kscope:ktime-mark-focus", { detail: { name: e.name, pc } }));
    } catch (err) { /* nothing listens */ }
  }

  function onCellClick(e) {
    // A tag cut at the pane's edge takes the pointer for its tip only; a click on it pins the row.
    if (e.target.closest && e.target.closest(".mk-tag")) return;
    const c = e.target.closest && e.target.closest(".sc-mark[data-mk]");
    if (!c) return;
    e.stopPropagation();                            // never pins the row
    e.preventDefault();
    const addr = +c.dataset.mk;
    if (!isFinite(addr)) return;
    if (S.st === "wait") { toast("the marks are still loading", true); return; }
    if (S.st !== "ok") { toast((S.err && S.err.error) || "no answer from the serve"); return; }
    if (OPEN && (OPEN.kind || !S.ro)) { endBracket(addr); return; }
    if (e.altKey && !S.ro) { post("add", { kind: "mark", name: freeName("mark"), at: hex(addr) }, curFlow()); return; }
    openMenu(c, addr);
  }
  function wire() {
    const pre = $("sass");
    if (!pre || pre.dataset.mkWired) return;
    pre.dataset.mkWired = "1";
    pre.addEventListener("click", onCellClick);
  }
  document.addEventListener("pointerdown", (e) => {
    if (MENU && !MENU.contains(e.target)) closeMenu();
    if (NAMER && !NAMER.contains(e.target)) closeNamer();
  }, true);
  // Follows its row on scroll and closes once the row leaves the pane; scroll events do not bubble, so capture them.
  function follow() {
    const pop = MENU || NAMER;
    if (!pop || POP_AT == null) return;
    const c = cellEl(POP_AT), pane = $("sassPane");
    const r = c && c.getBoundingClientRect(), pr = pane && pane.getBoundingClientRect();
    if (!r || !pr || r.bottom < pr.top || r.top > pr.bottom) { closeMenu(); closeNamer(); return; }
    if (c.closest(".row") !== TARGET) target(c);
    place(pop, c);
  }
  document.addEventListener("scroll", (e) => {
    const t = e.target, pop = MENU || NAMER;
    if (pop && !(t instanceof Node && pop.contains(t))) follow();
    if (BANNER && !BANNER.hidden) placeBanner();
  }, true);
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape" || e.defaultPrevented || !OPEN || MENU || NAMER) return;
    if (document.querySelector("dialog[open]")) return;
    e.preventDefault();
    cancelBracket();
  });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", wire);
  else wire();
  document.addEventListener("kscope:ktime-sections", () => { SECCACHE = null; repaint(); });
  if (window.KSettings && KSettings.on) KSettings.on("sasstrace.range", () => { TRACECACHE = null; repaint(); });

  function pinnedAddr() {
    try {
      const i = typeof window.pinnedRowIndex === "function" ? window.pinnedRowIndex() : null;
      if (i == null) return null;
      const c = window.SassFlow && SassFlow.current ? SassFlow.current() : null;
      const ins = c && c.insns ? c.insns[i] : null;
      return ins && ins.label == null && typeof ins.addr === "number" ? ins.addr : null;
    } catch (e) { return null; }
  }
  function whyNot() {
    if (S.noServe) return "this serve has no marks store";
    const s = subject();
    if (!s) return "needs a live kernel on the CUDA Explorer serve";
    if (s.peek) return "a peeked listing is read-only";
    if (s.prepatch) return "the pre-pass rows are never timed: show the patched listing";
    const flow = curFlow();
    if (flow && (keyOf(s) !== S.key || flow !== S.flow)) ask(flow, s);
    if (S.st !== "ok") return S.st === "wait" ? "the marks are still loading"
      : (S.err && S.err.error) || "the marks did not load";
    if (pinnedAddr() == null) return "pin a SASS row first (click it)";
    return "";
  }
  window.SassMarks = {
    // An answer about another listing is never handed out (e2e B6).
    list: () => (S.ans && aboutScreen() ? JSON.parse(JSON.stringify(S.ans)) : null),
    state: () => S.st,
    whyNot,
    bracketOpen: () => (OPEN ? { name: OPEN.name, pc: hex(OPEN.addr) } : null),
    markPinned() { const a = pinnedAddr(); if (a == null || whyNot()) return false; namer(a, "mark"); return true; },
    beginPinned() { const a = pinnedAddr(); if (a == null || whyNot()) return false; namer(a, "begin"); return true; },
    endPinned() { const a = pinnedAddr(); if (a == null || whyNot() || !OPEN) return false; endBracket(a); return true; },
    menuPinned() {
      const a = pinnedAddr();
      if (a == null || whyNot()) return false;
      let c = cellEl(a);
      if (!c) {                         // scrolled out of the painted window
        try { const w = window.RowWin && RowWin.of($("sass")); if (w && w.at) w.at(window.pinnedRowIndex(), true); }
        catch (e) { /* no windowed list */ }
        c = cellEl(a);
      }
      if (!c) return false;
      c.scrollIntoView({ block: "nearest" });
      openMenu(c, a);
      return true;
    },
    cancelBracket,
    refresh,
    _S: S, _menuItems: menuItems,
  };
})();
