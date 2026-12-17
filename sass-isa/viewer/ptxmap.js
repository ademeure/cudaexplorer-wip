import { Lifetime } from './lifecycle.mjs';
/* PTX ↔ SASS on one SM, drawn from the arch's correlation artifact (schemas/<arch>/ptx_correlation.json:
   tools/build_ptx_correlation_from_cubins.py, then tools/build_ptx_sass_oracle.py). Two tiers, never merged:
   corpus = lineinfo attribution in real cubins (the 20 most frequent counterparts per instruction; noisy,
   since ptxas moves, merges and hoists code), and exact = the ptxas oracle, whose probes' exact lineinfo
   names the statement each SASS instruction came from. NOP is left out of the corpus rows (padding).
   mountPtxMap(host, opts) -> {show(state), destroy()}; state: {corr, arch, focus, query, presMode,
   presOptions, loading, error}. opts: hrefFocus, hrefAtlasHead/Ptx/Op, atlasDoc, atlasRoute (atlas.js
   bridgeRoute, so an atlas link lands as labelled), atlasBridge (each head's links), follow, onFocus, onQuery, onPresence, presencePass
   (null = no per-SM evidence: hidden and counted), smStrip, pairBadges, hasPairExamples, openPair,
   probeId, exampleHtml, archLabel. */

function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  if (props) {
    for (const [k, v] of Object.entries(props)) {
      if (v == null || v === false) continue;
      if (k === 'class') n.className = v;
      else if (k === 'dataset') Object.assign(n.dataset, v);
      else if (k === 'style' && typeof v === 'object') Object.assign(n.style, v);
      else if (k === 'html') n.innerHTML = v;
      else if (k.startsWith('on') && typeof v === 'function') n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v === true ? '' : v);
    }
  }
  for (const c of kids.flat(Infinity)) {
    if (c == null || c === false) continue;
    n.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return n;
}

function ptxFamily(key) { return String(key).split(/[.\s]/)[0] || String(key); }
function sassMnemonic(head) { return String(head).split('.')[0] || String(head); }
// The first word past a guard, in SASS ('@P0 IADD3 ...') and PTX ('@p add.s32 ...') alike.
function sassHeadOf(text) {
  const w = String(text || '').trim().split(/\s+/);
  return (w[0] && w[0][0] === '@' ? w[1] : w[0]) || '';
}
const ptxOpcode = sassHeadOf;
// ptx_full joins statements with ';;', as tools/isa_atlas.py reads them.
function oracleStatements(ptxFull) {
  return String(ptxFull || '').split(';;').map(x => x.trim().replace(/;+$/, '').trim());
}

// {p, h, n, text} per lowering. With exact lineinfo each instruction goes to the statement its line names, n
// = the instructions that statement became; without it, only the record's own claim, n unknown.
function oraclePairs(rec, ptxKey = null, headKey = null) {
  if (!rec) return [];
  const seq = Array.isArray(rec.seq) ? rec.seq : [];
  const lines = rec.lineinfo_exact === true && Array.isArray(rec.seq_ptx_lines)
    && rec.seq_ptx_lines.length === seq.length ? rec.seq_ptx_lines : null;
  if (!lines) {
    const p = ptxKey != null ? String(ptxKey) : ptxOpcode(rec.ptx);
    const h = headKey != null ? headKey : (rec.sass_head || sassHeadOf(rec.sass));
    return p && h && h !== 'NOP' ? [{ p, h, n: null, text: rec.ptx ? String(rec.ptx) : p }] : [];
  }
  const stmts = oracleStatements(rec.ptx_full);
  // Code past the first unguarded EXIT is out of line (a slow path, a trap): lineinfo puts it on the last
  // line (ret), and it lowers no statement that can be named.
  const end = seq.findIndex(q => /^EXIT\b/.test(String((q && q[0]) || '').trim()));
  const byLine = new Map();
  lines.forEach((ln, i) => {
    if (!Number.isInteger(ln) || (end >= 0 && i > end)) return;
    if (!byLine.has(ln)) byLine.set(ln, []);
    byLine.get(ln).push(i);
  });
  const out = new Map();
  for (const [ln, idx] of byLine) {
    let text = ln === rec.target_line && rec.ptx ? String(rec.ptx).trim().replace(/;+$/, '').trim()
      : (ln > 0 && ln <= stmts.length ? stmts[ln - 1] : '');
    if (!text || text.startsWith('.')) continue;
    const p = ptxOpcode(text);
    if (!p) continue;
    for (const i of idx) {
      const h = sassHeadOf(seq[i] && seq[i][0]);
      const k = p + '\t' + h, cur = out.get(k);
      if (h && h !== 'NOP' && (!cur || idx.length < cur.n)) out.set(k, { p, h, n: idx.length, text });
    }
  }
  return [...out.values()];
}

// Fewest instructions first; on a tie the probe's own head before the heads its other instructions made.
function byLowering(a, b) {
  const own = ([k, x]) => (x && x.rec && x.rec.sass && sassHeadOf(x.rec.sass) === k ? 0 : 1);
  return ((a[1].n == null ? 1e9 : a[1].n) - (b[1].n == null ? 1e9 : b[1].n)) || (own(a) - own(b)) || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0);
}
function sortEntries(a, b) {
  return (b.total - a.total) || (b.exact.size - a.exact.size) || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
}
function newEntry(side, key) {
  // recs: the oracle records that name it; seqOnly: those naming it only as a line of their sequence, which one SM printed.
  return { side, key, total: 0, links: new Map(), exact: new Map(), recs: [], recSet: new Set(), seqOnly: new Set(),
    group: null, capped: false };
}

// An entry per PTX instruction and per SASS head, with families and mnemonics sorted by count.
function buildModel(corr) {
  const ptx = new Map(), sass = new Map();
  const P = k => { let e = ptx.get(k); if (!e) { e = newEntry('ptx', k); ptx.set(k, e); } return e; };
  const S = k => { let e = sass.get(k); if (!e) { e = newEntry('sass', k); sass.set(k, e); } return e; };
  // The artifact keeps an instruction's 20 most frequent counterparts: a full map may hold more.
  const CAP = 20;
  for (const [k, m] of Object.entries((corr && corr.ptx_to_sass) || {})) {
    const e = P(k);
    if (Object.keys(m || {}).length >= CAP) e.capped = true;
    for (const [h, n] of Object.entries(m || {})) if (h !== 'NOP' && n > 0) e.links.set(h, { n });
  }
  for (const [h, m] of Object.entries((corr && corr.sass_to_ptx) || {})) {
    if (h === 'NOP') continue;
    const e = S(h);
    if (Object.keys(m || {}).length >= CAP) e.capped = true;
    for (const [k, n] of Object.entries(m || {})) if (n > 0) e.links.set(k, { n });
  }
  const oracle = (corr && corr.oracle) || {};
  let nPairs = 0;
  // own: the record is about the entry, so it holds on every SM it lists; else the entry is a line of the
  // probe's sequence, printed on one SM.
  const named = (e, rec, own = true) => {
    if (!e.recSet.has(rec)) { e.recSet.add(rec); e.recs.push(rec); if (!own) e.seqOnly.add(rec); }
    else if (own) e.seqOnly.delete(rec);
  };
  const pair = (pr, rec, ownP, ownH) => {
    const a = P(pr.p), b = S(pr.h);
    named(a, rec, pr.p === ownP); named(b, rec, pr.h === ownH);
    const cur = a.exact.get(pr.h);
    const better = !cur || (pr.n != null && (cur.n == null || pr.n < cur.n));
    if (!cur) nPairs++;
    if (better) {
      const x = { n: pr.n, text: pr.text, rec };
      a.exact.set(pr.h, x);
      b.exact.set(pr.p, x);
    }
  };
  for (const [k, recs] of Object.entries(oracle.ptx_to_sass || {})) {
    if (!Array.isArray(recs)) continue;
    const e = P(k);
    for (const r of recs) {
      if (!r) continue;
      named(e, r);
      const h0 = r.sass_head || sassHeadOf(r.sass);
      for (const pr of oraclePairs(r, k, null)) pair(pr, r, e.key, h0);
    }
  }
  for (const [k, recs] of Object.entries(oracle.sass_to_ptx || {})) {
    if (!Array.isArray(recs) || k === 'NOP') continue;
    const e = S(k);
    for (const r of recs) {
      if (!r) continue;
      named(e, r);
      const p0 = r.ptx ? ptxOpcode(r.ptx) : null;
      for (const pr of oraclePairs(r, null, k)) pair(pr, r, p0, k);
    }
  }
  const groupsOf = (map, keyOf, side) => {
    const g = new Map();
    for (const e of map.values()) {
      e.total = 0;
      for (const l of e.links.values()) e.total += l.n;
      const k = keyOf(e.key);
      if (!g.has(k)) g.set(k, { side, key: k, members: [], total: 0, nExact: 0 });
      const grp = g.get(k);
      grp.members.push(e);
      e.group = grp;
    }
    for (const grp of g.values()) {
      grp.members.sort(sortEntries);
      for (const e of grp.members) { grp.total += e.total; if (e.exact.size) grp.nExact++; }
    }
    return [...g.values()].sort((a, b) => (b.total - a.total) || (b.nExact - a.nExact) || (a.key < b.key ? -1 : 1));
  };
  const families = groupsOf(ptx, ptxFamily, 'ptx');
  const mnemonics = groupsOf(sass, sassMnemonic, 'sass');
  const maxOf = xs => xs.reduce((a, x) => Math.max(a, x.total), 1);
  return {
    ptx, sass, families, mnemonics, nPairs,
    max: { ptx: maxOf(ptx.values()), sass: maxOf(sass.values()) },
    gmax: { ptx: maxOf(families), sass: maxOf(mnemonics) },
    meta: (corr && corr.meta) || {}, oracleMeta: oracle.meta || {},
  };
}

// 'exact' through its probes, else 'corpus', else null (the atlas cannot filter to it). `bridge` is the server's
// answer per head (GET /api/atlas_bridge), so the page holds no copy of the rule; without it, null.
function atlasLanding(m, p, mn, bridge) {
  const g = m.mnemonics.find(x => x.key === mn);
  let corpus = false;
  for (const e of (g ? g.members : [])) {
    const x = bridge && bridge[e.key];
    if (!x) continue;
    if (x.exact.includes(p)) return 'exact';
    if (x.corpus.includes(p)) corpus = true;
  }
  return corpus ? 'corpus' : null;
}
// For a link the atlas cannot filter: lowerings by fewest instructions, then the corpus's heads; the first
// `ok` accepts. {head, exact}: exact = a ptxas lowering, else co-attribution.
function atlasHeadFor(e, mn, ok = null) {
  const exact = [...e.exact].filter(([h]) => sassMnemonic(h) === mn)
    .sort(byLowering).map(([h]) => h);
  const corpus = [...e.links].filter(([h]) => sassMnemonic(h) === mn && !e.exact.has(h))
    .sort((a, b) => (b[1].n - a[1].n) || (a[0] < b[0] ? -1 : 1)).map(([h]) => h);
  for (const h of exact) if (!ok || ok(h)) return { head: h, exact: true };
  for (const h of corpus) if (!ok || ok(h)) return { head: h, exact: false };
  return null;
}
// {via: 'pin', lands} where the atlas can filter, else {via: 'head', head, exact, hyp} on a head it can show,
// else {via: 'op'}. The atlas's own document and route decide once the glue has them; until then the server's
// per-head answer, and a link that never offers the plain opcode.
function atlasLinkPlan(m, e, mn, doc = null, route = null, bridge = null) {
  if (doc && Array.isArray(doc.combos) && route) {
    const r = route(doc, { ptx: e.key });
    if (r && r.mode) return { via: 'pin', lands: r.mode };
    const h = atlasHeadFor(e, mn, x => !!route(doc, { head: headMods(x) }));
    if (!h) return { via: 'op' };
    const q = route(doc, { head: headMods(h.head) });
    return { via: 'head', ...h, hyp: !!(q && q.hyp) };
  }
  const lands = atlasLanding(m, e.key, mn, bridge);
  if (lands) return { via: 'pin', lands };
  const h = atlasHeadFor(e, mn);
  return h ? { via: 'head', ...h, hyp: false } : null;
}
// On the head where the atlas can show it, else the plain opcode; on it until the document says.
function atlasHeadPlan(head, doc = null, route = null) {
  if (!doc || !Array.isArray(doc.combos) || !route) return { via: 'head', head, exact: true, hyp: false };
  const q = route(doc, { head: headMods(head) });
  return q ? { via: 'head', head, exact: true, hyp: !!q.hyp } : { via: 'op' };
}
function headMods(h) { const s = String(h), i = s.indexOf('.'); return i < 0 ? '' : s.slice(i + 1); }

const MODELS = new WeakMap();
function modelFor(corr) {
  if (!corr || typeof corr !== 'object') return null;
  let m = MODELS.get(corr);
  if (!m) { m = buildModel(corr); MODELS.set(corr, m); }
  return m;
}

// n = corpus count, share = n over the entry's total, exact = the lowering or null. Corpus links by count,
// then lowerings the corpus never counted, direct ones first.
function counterparts(m, e) {
  if (!m || !e) return [];
  const out = new Map();
  for (const [k, l] of e.links) out.set(k, { key: k, n: l.n, share: e.total ? l.n / e.total : 0, exact: null });
  for (const [k, x] of e.exact) {
    const c = out.get(k);
    if (c) c.exact = x;
    else out.set(k, { key: k, n: 0, share: 0, exact: x });
  }
  const nOf = c => (c.exact && c.exact.n != null ? c.exact.n : 1e9);
  return [...out.values()].sort((a, b) => (b.n - a.n) || (nOf(a) - nOf(b)) || (a.key < b.key ? -1 : 1));
}

// counterpart -> corpus count (0 for a lowering the corpus never counted).
function litOf(m, item) {
  const lit = new Map();
  if (!m || !item) return lit;
  const entries = item.members ? item.members : [item];
  for (const e of entries) {
    for (const [k, l] of e.links) lit.set(k, (lit.get(k) || 0) + l.n);
    for (const k of e.exact.keys()) if (!lit.has(k)) lit.set(k, 0);
  }
  return lit;
}

// Entries whose name holds the query (a whole group whose own name does), past the SM-presence verdict.
// `only` keeps just those keys; `keep` is shown whatever the query says (the focus).
function filterGroups(m, side, q, pass = null, only = null, keep = null) {
  const groups = side === 'ptx' ? m.families : m.mnemonics;
  const needle = String(q || '').trim().toLowerCase();
  const out = [];
  let hidden = 0, matched = 0;
  for (const g of groups) {
    const gm = !!needle && g.key.toLowerCase().includes(needle);
    const members = [];
    for (const e of g.members) {
      const kept = keep != null && e.key === keep;
      if (!kept) {
        if (only && !only.has(e.key)) continue;
        const v = pass ? pass(e) : true;
        if (v !== true) { if (v == null) hidden++; continue; }
        if (!only && needle && !gm && !e.key.toLowerCase().includes(needle)) continue;
      }
      members.push(e);
      if (!kept) matched++;
    }
    if (members.length) out.push({ g, members });
  }
  return { groups: out, hidden, matched };
}

function linkedKeys(m, side, q, pass = null) {
  const { groups } = filterGroups(m, side, q, pass);
  const keys = new Set();
  for (const { members } of groups) for (const e of members) {
    for (const k of e.links.keys()) keys.add(k);
    for (const k of e.exact.keys()) keys.add(k);
  }
  return keys;
}

function preview(item, n = 3) {
  const lit = [...litOfItem(item)].sort((a, b) => b[1] - a[1]);
  return lit.slice(0, n).map(([k]) => k);
}
function litOfItem(item) {
  const lit = new Map();
  const entries = item.members ? item.members : [item];
  for (const e of entries) {
    for (const [k, l] of e.links) lit.set(k, (lit.get(k) || 0) + l.n);
    for (const k of e.exact.keys()) if (!lit.has(k)) lit.set(k, 0);
  }
  if (!item.members) return lit;
  const by = new Map();
  const keyOf = item.side === 'ptx' ? sassMnemonic : ptxFamily;
  for (const [k, n] of lit) by.set(keyOf(k), (by.get(keyOf(k)) || 0) + n);
  return by;
}

// Square root: the few dominant instructions stand apart (a log scale drew them alike) and a rare one still shows.
function barWidth(n, max) {
  if (!(n > 0) || !(max > 0)) return 0;
  return Math.max(0.015, Math.min(1, Math.sqrt(n / max)));
}
function fmtN(n) {
  if (!(n >= 0)) return '';
  if (n < 1000) return String(Math.round(n));
  if (n < 1e4) return (n / 1e3).toFixed(1).replace(/\.0$/, '') + 'k';
  if (n < 1e6) return Math.round(n / 1e3) + 'k';
  if (n < 1e7) return (n / 1e6).toFixed(1).replace(/\.0$/, '') + 'M';
  return Math.round(n / 1e6) + 'M';
}
function fmtFull(n) { return Number(n || 0).toLocaleString('en-US'); }
function fmtPct(x) {
  if (!(x > 0)) return '0%';
  const p = 100 * x;
  return (p >= 10 ? p.toFixed(0) : p >= 1 ? p.toFixed(1) : p < 0.1 ? '<0.1' : p.toFixed(1)) + '%';
}
function lowering(x) {
  if (!x || x.n == null) return 'ptxas lowering';
  return x.n === 1 ? 'direct' : `one of ${x.n}`;
}
function pairLabel(corr, ptx, head) {
  return corr.pair_examples?.[ptx]?.[head]?.length ? 'examples' : 'counts';
}

// The family or mnemonic part stands out, and the query is marked wherever it matches.
function nameParts(key, q) {
  const s = String(key);
  const cut = s.search(/[.\s]/);
  const lead = cut < 0 ? s.length : cut;
  const needle = String(q || '').trim().toLowerCase();
  const marks = new Array(s.length).fill(false);
  if (needle) {
    const low = s.toLowerCase();
    for (let i = low.indexOf(needle); i >= 0; i = low.indexOf(needle, i + 1)) {
      for (let j = i; j < i + needle.length; j++) marks[j] = true;
    }
  }
  const out = [];
  for (let i = 0; i < s.length; i++) {
    const b = i < lead, m = marks[i];
    const last = out[out.length - 1];
    if (last && last.b === b && last.m === m) last.t += s[i];
    else out.push({ t: s[i], b, m });
  }
  return out;
}

function stepIndex(n, i, key) {
  if (!n) return -1;
  if (key === 'Home') return 0;
  if (key === 'End') return n - 1;
  if (key === 'ArrowDown') return i < 0 ? 0 : Math.min(n - 1, i + 1);
  if (key === 'ArrowUp') return i < 0 ? 0 : Math.max(0, i - 1);
  return i;
}

const GROUP_ROWS = 12;
const QUERY_ROWS = 360;
const CP_ROWS = 40;
const EXACT_ROWS = 8;
const HOVER_GRACE_MS = 140;
const TIP_DELAY_MS = 380;
// A touch screen has no hover: no tooltips, and the hints that need one are hidden (CSS).
const NO_HOVER = () => typeof matchMedia === 'function' && matchMedia('(hover: none)').matches;

// Direct lowerings first, then opcodes holding at least `minShare` of its corpus count (a stray
// co-attribution is not where it goes). {mn, exact}.
function atlasTargets(e, minShare = 0.05, cap = 3) {
  const out = [];
  const add = (mn, exact) => { if (!out.some(x => x.mn === mn)) out.push({ mn, exact }); };
  for (const [h] of [...e.exact].sort(byLowering)) add(sassMnemonic(h), true);
  const by = new Map();
  for (const [h, l] of e.links) by.set(sassMnemonic(h), (by.get(sassMnemonic(h)) || 0) + l.n);
  for (const [mn, n] of [...by].sort((a, b) => b[1] - a[1])) if (e.total && n / e.total >= minShare) add(mn, false);
  return out.slice(0, cap);
}

export function mountPtxMap(host, opts = {}) {
  return new PtxMap(host, opts);
}

const makeEl = el;

class PtxMap {
  constructor(host, opts) {
    const lifecycle = this.lifecycle = new Lifetime(host, opts.parent || null);
    lifecycle.own(() => this.release());
    this.host = host;
    this.opts = opts;
    this.st = {};
    this.open = { ptx: new Set(), sass: new Set() };
    this.shut = { ptx: new Set(), sass: new Set() };
    this.all = { ptx: new Set(), sass: new Set() };
    this.openAll = false;
    this.cpAll = false;
    this.exactAll = false;
    this.side = 'ptx';
    this.full = false;
    this.about = false;
    this.hotTimer = null;
    this.tipTimer = null;
    this.tipAt = { x: 0, y: 0 };
    // Highlight and card keep the tooltip layer's clock (tooltips.js); the highlight leaves the title tips
    // their delay, the card warms them. Without the layer, the timers below.
    const VT = typeof window !== 'undefined' ? window.KTooltips : null;
    this.hotL = VT && VT.latch ? VT.latch(n => (n ? this.paintHot(this.sideOf(n), n) : this.paintHot(null)), HOVER_GRACE_MS, { warms: false }) : null;
    this.tipL = VT && VT.latch ? VT.latch(n => (n ? this.openTip(n) : this.closeTip())) : null;
    this.byTouch = () => !!(VT && VT.byTouch && VT.byTouch());
    host.classList.add('pm');
    this.tipEl = el('div', { class: 'pm-tip', role: 'tooltip' });
    document.body.append(this.tipEl);
    this._key = e => this.onKey(e);
    lifecycle.listen(document, 'keydown', this._key);
  }
  destroy() { this.lifecycle.close(); }
  release() {
    if (this.hotL) this.hotL.now();
    if (this.tipL) this.tipL.now();
    this.tipEl.remove();
    this.host.replaceChildren();
  }
  get m() { return modelFor(this.st.corr); }
  shown() { return !!this.host.getClientRects().length; }

  show(st, anchor = null) {
    if (!this.lifecycle.alive) return;
    const prev = this.st;
    this.st = Object.assign({}, st);
    const m = this.m;
    const f = this.st.focus;
    // A focus the artifact does not hold is dropped (the address bar keeps saying what was asked).
    this.focusEntry = null;
    if (m && f && f.key != null) {
      const key = f.key;
      this.focusEntry = (f.side === 'ptx' ? m.ptx : m.sass).get(key) || null;
      if (this.focusEntry) { this.open[f.side].add(this.focusEntry.group.key); this.shut[f.side].delete(this.focusEntry.group.key); }
    }
    this.missing = m && f && f.key != null && !this.focusEntry ? f : null;
    if (this.focusEntry) this.side = this.focusEntry.side;
    const sameFocus = (!prev.focus && !f) || (prev.focus && f && prev.focus.side === f.side && prev.focus.key === f.key);
    if (!sameFocus) { this.cpAll = false; this.exactAll = false; this.exOpen = false; }
    this.render(prev.corr === this.st.corr ? anchor || 'keep' : null);
  }

  // `anchor`: 'keep' holds each column's scroll where its mode did not change; {side, key, top} also puts
  // that row back where it was on screen.
  render(anchor = null) {
    const st = this.st, m = this.m;
    const q0 = this.qEl && document.activeElement === this.qEl ? [this.qEl.selectionStart, this.qEl.selectionEnd] : null;
    const was = this.snapshot();
    this.host.replaceChildren();
    this.hideTip();
    if (this.hotL) this.hotL.now();
    this.host.classList.toggle('pm-full', this.full);
    const root = el('div', { class: 'pm-root' });
    this.host.append(root);
    this.rootEl = root;
    root.append(this.renderHead());
    if (q0 && this.qEl) { this.qEl.focus({ preventScroll: true }); this.qEl.setSelectionRange(...q0); }
    this.colsEl = null;
    if (st.error || (!m && !st.loading)) {
      root.append(el('div', { class: 'pm-empty' }, st.error || `No PTX correlation for ${this.archName()}.`));
      return;
    }
    if (!m) {
      root.append(el('div', { class: 'pm-cols' },
        ['ptx', 'sass'].map(side => el('section', { class: 'pm-col', dataset: { side } },
          el('div', { class: 'pm-colh' }, el('span', { class: 'pm-skel', style: { width: '40%' } })),
          el('div', { class: 'pm-list' }, Array.from({ length: 14 }, (_, i) => el('div', { class: 'pm-skel row', style: { width: `${92 - (i * 37) % 40}%` } })))))));
      return;
    }
    this.renderCols(anchor ? was : null, typeof anchor === 'object' ? anchor : null);
  }

  snapshot() {
    if (!this.lists) return null;
    const out = {};
    for (const s of ['ptx', 'sass']) {
      const l = this.lists[s];
      if (!l || !l.isConnected) continue;
      const stop = l.querySelector('[tabindex="0"]');
      out[s] = { mode: l.dataset.mode, top: l.scrollTop, stop: stop ? stopKey(stop) : null };
    }
    return out;
  }
  anchorOf(side, key) {
    const list = this.lists && this.lists[side];
    const r = list && list.querySelector(`.pm-row[data-k="${cssEsc(key)}"]`);
    return r ? { side, key, top: r.getBoundingClientRect().top - list.getBoundingClientRect().top } : null;
  }

  renderCols(was = null, anchor = null) {
    const cols = el('div', { class: 'pm-cols', dataset: { show: this.side } });
    this.lists = {};
    for (const side of ['ptx', 'sass']) cols.append(this.renderColumn(side));
    if (this.colsEl && this.colsEl.isConnected) this.colsEl.replaceWith(cols);
    else this.rootEl.append(cols);
    this.colsEl = cols;
    let revealed = false;
    for (const s of ['ptx', 'sass']) {
      const l = this.lists[s];
      const same = was && was[s] && was[s].mode === l.dataset.mode;
      if (same) l.scrollTop = was[s].top;
      // One tab stop per column: the one it had, else the focus, else the first.
      const items = this.items(s);
      const stop = (same && was[s].stop && items.find(x => stopKey(x) === was[s].stop))
        || items.find(x => x.classList.contains('focus')) || items[0];
      if (stop) stop.setAttribute('tabindex', '0');
    }
    if (anchor) {
      const l = this.lists[anchor.side];
      const r = l && l.querySelector(`.pm-row[data-k="${cssEsc(anchor.key)}"]`);
      if (r) {
        l.scrollTop += (r.getBoundingClientRect().top - l.getBoundingClientRect().top) - anchor.top;
        revealed = true;
      }
    }
    if (this.focusEntry && !revealed) this.revealFocus();
  }

  archName() { return this.opts.archLabel ? this.opts.archLabel(this.st.arch) : String(this.st.arch || '').replace(/^sm_/, 'SM ').toUpperCase(); }

  renderHead() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const st = this.st, m = this.m;
    const head = el('div', { class: 'pm-head' });
    const title = el('div', { class: 'pm-title' },
      el('h2', null, 'PTX', el('span', { class: 'arr' }, ' ↔ '), 'SASS'),
      el('span', { class: 'pm-lead' }, `what each PTX instruction becomes on ${this.archName()}, and where each SASS head comes from`));
    const stats = el('div', { class: 'pm-stats' });
    if (m) {
      const cubins = m.meta.processed;
      stats.append(
        el('span', { class: 'pm-stat', title: 'PTX instructions from the historical sample and the ptxas probes combined.' }, el('b', null, fmtFull(m.ptx.size)), 'PTX'),
        el('span', { class: 'pm-stat', title: 'SASS heads (mnemonic and modifiers as nvdisasm prints them)' }, el('b', null, fmtFull(m.sass.size)), 'SASS heads'),
        el('span', { class: 'pm-stat ok', title: 'distinct (PTX, SASS head) lowerings the ptxas probes name through exact lineinfo' }, el('b', null, fmtFull(m.nPairs)), 'ptxas lowerings'));
      if (cubins) stats.append(el('span', { class: 'pm-stat', title: 'Compiled files counted in a separate study of PTX line mappings. Corpus Search uses its own collection.' }, el('b', null, fmtFull(cubins)), 'historical cubins'));
    }
    const tools = el('div', { class: 'pm-tools' });
    this.qEl = el('input', { class: 'pm-q', type: 'search', placeholder: 'filter PTX or SASS…  (e.g. fma, IMAD.WIDE)', value: st.query || '',
      spellcheck: 'false', autocomplete: 'off', 'aria-label': 'filter PTX instructions and SASS heads' });
    lifecycle.listen(this.qEl, 'input', () => this.setQuery(this.qEl.value, true));
    lifecycle.listen(this.qEl, 'keydown', e => {
      if (e.key === 'Enter') { e.preventDefault(); this.setQuery(this.qEl.value); this.focusFirstMatch(); }
      else if (e.key === 'ArrowDown') { e.preventDefault(); this.moveInto(this.side === 'sass' ? 'sass' : 'ptx'); }
    });
    tools.append(el('label', { class: 'pm-qwrap' }, el('span', { class: 'ic', 'aria-hidden': 'true' }, '⌕'), this.qEl,
      el('kbd', null, '/')));
    if (st.presOptions && st.presOptions.length) {
      const sel = el('select', { class: 'pm-sel', 'aria-label': 'SM presence',
        title: 'Keep what the ptxas probes show on this SM: new = on it but not on its last major generation (103+ vs 100, 100 vs 90, 86/89/90 vs 80, 80 vs 75); unique = only on it. The corpus counts are pooled, so a filter hides what only the corpus holds (counted).' },
        st.presOptions.map(o => el('option', { value: o.value, disabled: !!o.disabled, selected: o.value === (st.presMode || 'all') }, o.label)));
      lifecycle.listen(sel, 'change', () => { if (this.opts.onPresence) this.opts.onPresence(sel.value); });
      tools.append(el('label', { class: 'pm-selwrap' }, el('span', { class: 'faint' }, 'SM presence'), sel));
    }
    if (m) {
      tools.append(el('button', { class: 'pm-btn pm-openall',
        onclick: () => {
          this.openAll = !this.openAll;
          for (const set of [this.open.ptx, this.open.sass, this.shut.ptx, this.shut.sass]) set.clear();
          this.render('keep');
        } },
      this.openAll ? 'close all' : 'open all'));
    }
    const chip = this.focusChip();
    if (chip) tools.append(chip);
    const right = el('div', { class: 'pm-right' },
      el('button', { class: 'pm-btn' + (this.about ? ' on' : ''), 'aria-expanded': String(this.about),
        'aria-label': 'about the data', onclick: () => { this.about = !this.about; this.render('keep'); } }, el('span', { class: 'pm-long' }, 'about the data'), el('span', { class: 'pm-short' }, 'about')),
      el('button', { class: 'pm-btn pm-fs', title: this.full ? 'leave full screen (Esc)' : 'full screen', 'aria-pressed': String(this.full),
        onclick: () => this.setFull(!this.full) }, this.full ? '✕' : '⤢'));
    head.append(el('div', { class: 'pm-top' }, title, stats), el('div', { class: 'pm-bar' }, tools, right));
    if (this.about) head.append(this.renderAbout());
    if (this.missing) {
      head.append(el('div', { class: 'pm-note warn' },
        `${this.missing.key} is not in ${this.archName()}'s correlation`, ' ',
        el('button', { class: 'pm-btn', onclick: () => this.setFocus(null) }, 'clear')));
    }
    return head;
  }

  renderAbout() {
    const m = this.m;
    const meta = (m && m.meta) || {}, om = (m && m.oracleMeta) || {};
    const li = om.lineinfo || {};
    return el('div', { class: 'pm-about' },
      el('div', { class: 'pm-ab' }, el('b', null, 'Historical line mappings'),
        ` — ${meta.processed ? fmtFull(meta.processed) + ' cubins' : 'cubins'} built with --generate-line-info. `,
        'Each count tells how often a SASS instruction mapped to a PTX line containing that operation. Corpus Search uses a different set of examples. ',
        'A match can be indirect because ptxas moves and merges code. The table keeps the 20 most frequent counterparts per instruction and excludes NOP padding.'),
      el('div', { class: 'pm-ab' }, el('b', { class: 'ok' }, '✓ ptxas lowerings'),
        ` — ${om.rows ? fmtFull(om.rows) + ' ' : ''}probes compiled through ptxas; exact lineinfo names the statement each instruction came from${li.attributed_instructions ? ` (${fmtFull(li.attributed_instructions)} instructions attributed)` : ''}. `,
        'Direct: the statement became that one instruction; one of n: part of an n-instruction lowering. Ground truth, and it covers what real kernels never emit.'),
      el('div', { class: 'pm-ab' }, el('b', null, 'Reading it'),
        ' — hover lights what an entry links to on the other side; a click focuses it and lists its counterparts, and each of those can be focused in turn. ',
        'In a counterpart row, ', el('span', { class: 'px-sub-co px-co-solo' }, 'solo'), ' / ', el('span', { class: 'px-sub-co px-co-mid' }, '+2'),
        ' = other SASS in the same line group (NOP excluded; hover for the drill-down), ', el('span', { class: 'px-sub-warn warn-soft' }, '!'),
        ' = the line table\'s target was a label, directive or stack setup (likely noise).'));
  }

  focusChip() {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const e = this.focusEntry;
    if (!e) return null;
    return el('span', { class: 'pm-chip', dataset: { side: e.side } },
      el('span', { class: 'faint' }, e.side === 'ptx' ? 'PTX' : 'SASS'),
      el('span', { class: 'k' }, e.key),
      el('button', { 'aria-label': `stop focusing on ${e.key}`, onclick: () => this.setFocus(null) }, '×'));
  }

  // Families or mnemonics in browse; in focus, the other column lists the focused entry's counterparts.
  renderColumn(side) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const m = this.m, st = this.st, f = this.focusEntry;
    const col = el('section', { class: 'pm-col', dataset: { side } });
    const list = el('div', { class: 'pm-list', role: 'list', 'aria-label': side === 'ptx' ? 'PTX instructions' : 'SASS heads',
      dataset: { mode: f && f.side !== side ? 'cp:' + f.key : 'browse' } });
    this.lists[side] = list;
    const other = side === 'ptx' ? 'sass' : 'ptx';
    const label = side === 'ptx' ? 'PTX' : 'SASS';
    const switcher = el('div', { class: 'pm-switch', role: 'tablist' },
      ['ptx', 'sass'].map(s => el('button', { role: 'tab', class: s === side ? 'on' : '', 'aria-selected': String(s === side),
        onclick: () => { if (this.side !== s) { this.side = s; this.redraw(); } } }, s === 'ptx' ? 'PTX → SASS' : 'SASS → PTX')));
    if (f && f.side === other) {
      const cps = counterparts(m, f);
      const shown = this.cpAll ? cps : cps.slice(0, CP_ROWS);
      const nEx = cps.filter(c => c.exact).length;
      col.append(el('div', { class: 'pm-colh cp' }, switcher,
        el('span', { class: 'lab' }, side === 'sass' ? 'SASS from ' : 'PTX behind '),
        el('span', { class: 'k' }, f.key),
        el('span', { class: 'pm-sub', title: 'corpus lines, then the ptxas lowerings the corpus never counted' },
          `${cps.length} ${side === 'sass' ? 'head' : 'instruction'}${cps.length === 1 ? '' : 's'}${nEx ? ` · ${nEx} ✓` : ''}`)));
      if (!cps.length) list.append(el('div', { class: 'pm-empty' }, `Nothing on the ${label} side names ${f.key}.`));
      for (const c of shown) list.append(this.cpRow(f, c));
      if (cps.length > shown.length) list.append(this.moreBtn(`all ${fmtFull(cps.length)}`, () => { this.cpAll = true; this.redraw(); }));
      if (f.capped) list.append(el('div', { class: 'pm-note faint' }, `The artifact records the 20 most frequent corpus counterparts of each ${f.side === 'ptx' ? 'instruction' : 'head'}: ${f.key} may have more.`));
      col.append(list);
      this.bindList(list, side);
      return col;
    }
    const pass = st.presMode && st.presMode !== 'all' && this.opts.presencePass ? this.opts.presencePass : null;
    const q = String(st.query || '').trim();
    let res = filterGroups(m, side, q, pass, null, f && f.side === side ? f.key : null);
    let linkedNote = null;
    if (q && !res.matched) {
      const keys = linkedKeys(m, other, q, pass);
      if (keys.size) {
        res = filterGroups(m, side, '', pass, keys, f && f.side === side ? f.key : null);
        linkedNote = el('div', { class: 'pm-note' }, `No ${label} name holds “${q}”: these are linked to the ${side === 'ptx' ? 'SASS heads' : 'PTX instructions'} that do.`);
      }
    }
    const nEntries = res.groups.reduce((a, g) => a + g.members.length, 0);
    col.append(el('div', { class: 'pm-colh' }, switcher,
      el('span', { class: 'lab' }, label),
      el('span', { class: 'pm-sub', title: side === 'ptx' ? 'families = the first dotted part of the opcode' : 'opcodes and their heads' },
        q ? `${fmtFull(nEntries)} ${side === 'ptx' ? 'instruction' : 'head'}${nEntries === 1 ? '' : 's'} in ${res.groups.length} ${side === 'ptx' ? 'famil' + (res.groups.length === 1 ? 'y' : 'ies') : 'opcode' + (res.groups.length === 1 ? '' : 's')}`
          : `${fmtFull(res.groups.length)} ${side === 'ptx' ? 'families' : 'opcodes'} · ${fmtFull(nEntries)} ${side === 'ptx' ? 'instructions' : 'heads'}`)));
    if (linkedNote) list.append(linkedNote);
    if (!res.groups.length) {
      list.append(el('div', { class: 'pm-empty' }, q ? `No ${label} matches “${q}”.` : `No ${label} entries.`));
    }
    // A query opens the groups it matches while the budget lasts (a one-letter query matches thousands).
    let budget = QUERY_ROWS;
    for (const { g, members } of res.groups) {
      const focusHere = f && f.group === g;
      const byQuery = !!q && budget > 0;
      if (byQuery) budget -= Math.min(members.length, GROUP_ROWS) + 1;
      const open = focusHere || (!this.shut[side].has(g.key)
        && (this.openAll || byQuery || this.open[side].has(g.key) || (members.length === 1 && g.members.length === 1)));
      if (g.members.length === 1 && members.length === 1) {
        list.append(this.row(members[0], { solo: true }));
        if (focusHere) list.append(this.detail(f));
        continue;
      }
      const grp = el('div', { class: 'pm-grp' + (open ? ' open' : ''), dataset: { g: g.key } });
      grp.append(this.groupHead(g, members, open));
      if (open) {
        const body = el('div', { class: 'pm-members' });
        const all = this.all[side].has(g.key);
        let shown = all ? members : members.slice(0, GROUP_ROWS);
        if (f && f.group === g && !shown.includes(f)) shown = shown.concat([f]);
        for (const e of shown) {
          body.append(this.row(e));
          if (e === f) body.append(this.detail(f));
        }
        if (members.length > shown.length) {
          body.append(this.moreBtn(`all ${fmtFull(members.length)}${q ? ' matching' : ''} in ${g.key}`, () => { this.all[side].add(g.key); this.redraw(); }));
        }
        grp.append(body);
      }
      list.append(grp);
    }
    if (res.hidden) {
      list.append(el('div', { class: 'pm-note faint' },
        `${fmtFull(res.hidden)} ${side === 'ptx' ? 'instruction' : 'head'}${res.hidden === 1 ? '' : 's'} hidden that the SMs cannot be compared on: no probe prints them, and the corpus counts are pooled.`));
    }
    col.append(list);
    this.bindList(list, side);
    return col;
  }

  // The keyboard lands on the first row it reveals.
  moreBtn(label, onclick) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    return el('button', { class: 'pm-more', tabindex: '-1', onclick: ev => {
      const b = ev.currentTarget, list = b.closest('.pm-list');
      const side = list && list.parentElement ? list.parentElement.dataset.side : null;
      const at = side ? this.items(side).indexOf(b) : -1;
      const keys = document.activeElement === b;
      onclick();
      if (keys && side && at >= 0) { const n = this.items(side)[at]; if (n) this.rove(side, n); }
    } }, label, ' ▾');
  }

  groupHead(g, members, open) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const side = g.side, max = this.m.gmax[side];
    const pv = preview(g);
    const total = members === g.members ? g.total : members.reduce((a, e) => a + e.total, 0);
    const n = members.length;
    return el('button', { class: 'pm-gh', type: 'button', tabindex: '-1', 'aria-expanded': String(open), dataset: { g: g.key },
      onclick: () => this.toggleGroup(g) },
    el('span', { class: 'car', 'aria-hidden': 'true' }),
    el('span', { class: 'nm' }, this.nameEls(g.key)),
    el('span', { class: 'n' }, n < g.members.length ? `${n}/${g.members.length}` : String(n)),
    g.nExact ? el('span', { class: 'ok' }, '✓') : el('span', { class: 'ok none' }),
    el('span', { class: 'to' }, pv.length ? [side === 'ptx' ? '→ ' : '← ', pv.join(' · ')] : ''),
    el('span', { class: 'pc' }),
    this.bar(total, max),
    total ? el('span', { class: 'ct' }, fmtN(total)) : el('span', { class: 'ct only' }, 'ptxas'));
  }

  nameEls(key) {
    return nameParts(key, this.st.query).map(p => (p.m ? el('mark', { class: p.b ? 'b' : '' }, p.t) : p.b ? el('b', null, p.t) : p.t));
  }

  bar(n, max, share = null) {
    const w = share != null ? Math.max(share > 0 ? 0.015 : 0, Math.min(1, share)) : barWidth(n, max);
    return el('span', { class: 'bar' + (share != null ? ' lin' : '') }, el('i', { style: { width: `${(100 * w).toFixed(1)}%` } }));
  }

  // A real link to its focus (middle-click opens it in a tab).
  row(e, o = {}) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const side = e.side, f = this.focusEntry;
    const pv = preview(e);
    const href = this.opts.hrefFocus ? this.opts.hrefFocus(side, e.key) : '#';
    const on = f === e;
    const r = el('a', { class: 'pm-row' + (o.solo ? ' solo' : '') + (on ? ' focus' : ''), href, tabindex: '-1', role: 'listitem',
      'aria-current': on ? 'true' : null, dataset: { k: e.key },
      onclick: ev => { if (plainClick(ev)) { ev.preventDefault(); this.setFocus(on ? null : { side, key: e.key }); } } },
    // A family of one stands among the group heads.
    o.solo ? el('span', { class: 'car', 'aria-hidden': 'true' }) : null,
    el('span', { class: 'nm' }, this.nameEls(e.key)),
    o.solo ? el('span', { class: 'n' }) : null,
    e.exact.size ? el('span', { class: 'ok' }, '✓') : el('span', { class: 'ok none' }),
    el('span', { class: 'to' }, pv.length ? [side === 'ptx' ? '→ ' : '← ', pv.join(' · ')] : ''),
    el('span', { class: 'pc' }),
    this.bar(e.total, this.m.max[side]),
    e.total ? el('span', { class: 'ct' }, fmtN(e.total)) : el('span', { class: 'ct only' }, 'ptxas'));
    return r;
  }

  // Its share of the focus's corpus count, its lowering, the pair's statistics.
  cpRow(f, c) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const side = f.side === 'ptx' ? 'sass' : 'ptx';
    const e = (side === 'ptx' ? this.m.ptx : this.m.sass).get(c.key);
    const pairPtx = f.links.has(c.key) ? (f.side === 'ptx' ? f.key : c.key) : null;
    const pairHead = f.side === 'ptx' ? c.key : f.key;
    const href = e && this.opts.hrefFocus ? this.opts.hrefFocus(side, c.key) : null;
    const badges = c.n && pairPtx && this.opts.pairBadges ? el('span', { class: 'bd', html: this.opts.pairBadges(pairPtx, pairHead) }) : el('span', { class: 'bd' });
    const label = c.n && pairPtx && this.opts.hasPairExamples?.(pairPtx, pairHead) && pairLabel(this.st.corr, pairPtx, pairHead);
    const exBtn = label
      ? el('button', { class: 'pm-ex', type: 'button', tabindex: '-1', dataset: { ptx: pairPtx }, 'aria-label': `${label} for ${pairHead} and ${pairPtx}`,
        onclick: ev => { ev.preventDefault(); ev.stopPropagation(); if (this.opts.openPair) this.opts.openPair(pairPtx, pairHead); } }, label)
      : el('span', { class: 'pm-ex none' });
    const tag = c.exact ? el('span', { class: 'lw' + (c.exact.n === 1 ? ' direct' : '') }, '✓', el('span', { class: 'lwt' }, ' ' + lowering(c.exact)))
      : el('span', { class: 'lw none' });
    const kids = [
      el('span', { class: 'nm' }, this.nameEls(c.key)),
      tag, badges, exBtn,
      el('span', { class: 'pc' }),
      c.n ? this.bar(c.n, 0, c.share) : el('span', { class: 'bar none' }),
      c.n ? el('span', { class: 'ct' }, fmtPct(c.share), el('span', { class: 'faint' }, ' ' + fmtN(c.n)))
        : el('span', { class: 'ct only' }, 'ptxas'),
    ];
    const data = { k: c.key, pair: '1' };
    if (!href) return el('div', { class: 'pm-row cp dead', role: 'listitem', dataset: data }, kids);
    return el('a', { class: 'pm-row cp', href, tabindex: '-1', role: 'listitem', dataset: data,
      onclick: ev => { if (plainClick(ev) && !ev.target.closest('.px-sub-co, .px-sub-warn, .pm-ex')) { ev.preventDefault(); this.setFocus({ side, key: c.key }); } } }, kids);
  }

  detail(e) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const lifecycle = this.lifecycle;
    const m = this.m, st = this.st;
    const side = e.side, other = side === 'ptx' ? 'sass' : 'ptx';
    const d = el('div', { class: 'pm-detail', dataset: { side } });
    const top = el('div', { class: 'pm-d-top' });
    top.append(el('div', { class: 'pm-d-line' },
      e.total ? el('span', null, el('b', null, fmtFull(e.total)), side === 'ptx'
        ? ' SASS instructions mapped to its lines in the historical sample' : ' of its instructions mapped to PTX lines in the historical sample')
        : el('span', { class: 'faint' }, 'Only the ptxas probes contain this instruction.')));
    const strip = this.opts.smStrip ? this.opts.smStrip(e) : null;
    if (strip && strip.fleet && strip.fleet.length) {
      top.append(el('div', { class: 'pm-sms', title: 'SMs whose ptxas probes name it (per-SM evidence comes from the probes only)' },
        el('span', { class: 'faint' }, 'ptxas on'),
        strip.fleet.map(a => {
          const has = strip.has.has(a), cov = !strip.covered || strip.covered.has(a);
          return el('span', { class: 'pm-sm' + (has ? ' has' : cov ? '' : ' unk') + (a === st.arch ? ' cur' : ''),
            title: has ? `${a}: a probe names it` : cov ? `${a}: no probe names it`
              : `${a}: unknown (no probe data there, or the cross-SM index, which lists the probes' own targets and heads, does not list it)` }, a.replace(/^sm_/, ''));
        })));
    }
    d.append(top);
    const ex = [...e.exact].sort(byLowering).map(([k, x]) => ({ k, x }));
    const sec = el('div', { class: 'pm-d-sec' });
    sec.append(el('h4', null, side === 'ptx' ? 'ptxas lowers it to' : 'ptxas lowers to it', ex.length
      ? el('span', { class: 'faint' }, ` · ${ex.length} ${other === 'sass' ? 'head' : 'instruction'}${ex.length === 1 ? '' : 's'}`,
        el('span', { class: 'pm-hover' }, ' · hover one for its probe')) : null));
    if (!ex.length) {
      sec.append(el('div', { class: 'faint pm-d-none' }, side === 'ptx'
        ? 'No ptxas probe names a SASS instruction from it.' : 'No ptxas probe names a PTX statement behind it.'));
    }
    const shownEx = this.exactAll ? ex : ex.slice(0, EXACT_ROWS);
    for (const { k, x } of shownEx) {
      const id = x.rec && this.opts.probeId ? this.opts.probeId(x.rec) : null;
      const target = (other === 'ptx' ? m.ptx : m.sass).get(k);
      const href = target && this.opts.hrefFocus ? this.opts.hrefFocus(other, k) : null;
      const name = side === 'ptx' ? el('span', { class: 'nm' }, this.nameEls(k))
        : el('span', { class: 'nm stmt' }, stmtEls(x.text, k));
      const rowKids = [el('span', { class: 'arrow' }, side === 'ptx' ? '→' : '←'), name,
        el('span', { class: 'lw' + (x.n === 1 ? ' direct' : '') }, lowering(x)),
        x.rec && x.rec.family ? el('span', { class: 'fam faint' }, x.rec.family) : null];
      const props = { class: 'pm-ex-row', dataset: Object.assign({ k }, id ? { probeEx: id } : {}), title: null };
      sec.append(href ? el('a', Object.assign(props, { href, tabindex: '-1',
        onclick: ev => { if (plainClick(ev)) { ev.preventDefault(); this.setFocus({ side: other, key: k }); } } }), rowKids)
        : el('div', props, rowKids));
    }
    if (ex.length > shownEx.length) sec.append(this.moreBtn(`all ${fmtFull(ex.length)}`, () => { this.exactAll = true; this.redraw(); }));
    d.append(sec);
    // On a phone the other column is hidden, so the counterparts are listed here.
    const cps = counterparts(m, e).filter(c => c.n);
    if (cps.length) {
      const pairs = el('div', { class: 'pm-d-sec pm-d-pairs' },
        el('h4', null, side === 'ptx' ? 'SASS on its lines in the historical sample' : 'PTX lines in the historical sample', el('span', { class: 'faint' }, ` · ${cps.length}`)));
      for (const c of cps.slice(0, this.cpAll ? cps.length : 12)) pairs.append(this.cpRow(e, c));
      if (!this.cpAll && cps.length > 12) pairs.append(this.moreBtn(`all ${cps.length}`, () => { this.cpAll = true; this.redraw(); }));
      d.append(pairs);
    }
    if (side === 'sass') {
      const exs = (st.corr.examples || {})[e.key] || [];
      if (exs.length && this.opts.exampleHtml) {
        const stats = (st.corr.examples_stats || {})[e.key];
        const label = st.corr.corpus_profiles ? `${exs.length} demo example${exs.length === 1 ? '' : 's'}` : stats && stats.total
          ? `${exs.length} corpus example${exs.length === 1 ? '' : 's'} · ${fmtFull(stats.distinct)} distinct form${stats.distinct === 1 ? '' : 's'} in ${fmtFull(stats.total)}`
          : `${exs.length} corpus example${exs.length === 1 ? '' : 's'}`;
        const det = el('details', { class: 'pm-d-exs' }, el('summary', null, label));
        const fill = () => {
          if (det.open && !det.dataset.filled) { det.dataset.filled = '1'; det.append(el('div', { class: 'pm-d-exbody', html: exs.map(x => this.opts.exampleHtml(x)).join('') })); }
        };
        lifecycle.listen(det, 'toggle', () => { this.exOpen = det.open; fill(); });
        if (this.exOpen) { det.open = true; fill(); }
        d.append(det);
      }
    }
    const box = this.linksBox(e);
    if (box) d.append(box);
    return d;
  }

  // A head opens its opcode focused on it; a PTX instruction opens each opcode it lowers to, filtered to it.
  linksBox(e) {
    const links = this.atlasLinks(e);
    if (!links.length) return null;
    const box = el('div', { class: 'pm-d-links' });
    if (e.side !== 'ptx') { box.append(el('span', { class: 'faint' }, 'open in the atlas:'), ...links); return box; }
    const by = v => links.filter(a => a.dataset.via === v);
    const pin = by('pin'), hd = by('head'), op = by('op');
    const lead = (first, rest, n) => el('span', { class: 'faint' + (n ? ' or' : '') }, n ? rest : first);
    if (pin.length) box.append(el('span', { class: 'faint' }, ['open in the atlas, filtered to ', el('span', { class: 'k' }, e.key), ':']), ...pin);
    if (hd.length) {
      const what = hd.every(a => a.dataset.exact === '1') ? `the head${hd.length > 1 ? 's' : ''} it goes to:` : `a head:`;
      box.append(lead(`open in the atlas on ${what}`, `or on ${what}`, pin.length), ...hd);
    }
    if (op.length) box.append(lead('open in the atlas:', 'or open:', pin.length + hd.length), ...op);
    return box;
  }
  // Redraw the focus's links alone, keeping the keyboard on the same target, else the same place.
  refreshLinks() {
    const f = this.focusEntry;
    if (!f || !this.colsEl) return;
    const old = this.colsEl.querySelector('.pm-detail .pm-d-links');
    const box = this.linksBox(f);
    if (old && box && old.isEqualNode(box)) return;
    const act = old && old.contains(document.activeElement) ? document.activeElement : null;
    const at = act ? [...old.querySelectorAll('.pm-atlas')].indexOf(act) : -1;
    if (old && box) old.replaceWith(box);
    else if (old) old.remove();
    else if (box) { const d = this.colsEl.querySelector('.pm-detail'); if (d) d.append(box); }
    if (!act) return;
    const links = box ? [...box.querySelectorAll('.pm-atlas')] : [];
    const to = links.find(a => a.getAttribute('href') === act.getAttribute('href')) || links[Math.min(Math.max(at, 0), links.length - 1)]
      || this.colsEl.querySelector('.pm-row.focus');
    if (to) to.focus({ preventScroll: true });
  }
  atlasDocOf(mn) { return this.opts.atlasDoc ? this.landed(this.opts.atlasDoc(mn)) : null; }
  // The answer, null (none), or undefined while it loads (the links redraw when it lands).
  landed(v) {
    const lifecycle = this.lifecycle;
    if (!v || typeof v.then !== 'function') return v || null;
    // Each promise is waited on once.
    this.docOf = this.docOf || new WeakMap();
    if (!this.docOf.has(v)) {
      this.docOf.set(v, undefined);
      v.then(lifecycle.guard(d => { this.docOf.set(v, d || null); this.refreshLinks(); }), lifecycle.guard(() => { this.docOf.set(v, null); }));
    }
    return this.docOf.get(v);
  }

  atlasLinks(e) {
    const el = (...args) => this.lifecycle.element(makeEl, ...args);
    const out = [], o = this.opts, route = o.atlasRoute || null;
    const link = (href, kids, title) => el('a', { class: 'pm-atlas', href, title,
      onclick: ev => { if (plainClick(ev) && o.follow) { ev.preventDefault(); o.follow(href); } } }, kids, el('span', { class: 'go' }, ' ↗'));
    const hyp = ': a hypothesis there (declared by the schema, never printed in its corpus)';
    const push = (plan, mn, title) => {
      const href = plan.via === 'pin' ? (o.hrefAtlasPtx ? o.hrefAtlasPtx(e.key, mn) : null)
        : plan.via === 'head' ? (o.hrefAtlasHead ? o.hrefAtlasHead(plan.head) : null)
        : o.hrefAtlasOp ? o.hrefAtlasOp(mn) : null;
      if (!href) return;
      const tilde = plan.via === 'pin' ? plan.lands === 'corpus' : plan.via === 'head' ? !plan.exact : false;
      const name = el('b', null, plan.via === 'head' ? plan.head : mn);
      const a = link(href, tilde ? [el('span', { class: 'faint' }, '~ '), name] : name, title);
      a.dataset.via = plan.via;
      if (plan.via === 'head' && plan.exact) a.dataset.exact = '1';
      out.push(a);
    };
    if (e.side === 'sass') {
      const mn = sassMnemonic(e.key);
      const plan = atlasHeadPlan(e.key, this.atlasDocOf(mn), route);
      push(plan, mn, plan.via === 'head' ? `open ${mn} in the atlas on ${e.key}${plan.hyp ? hyp : ''}`
        : `open ${mn} in the atlas: it cannot show ${e.key}, which the schema does not declare and the corpus never printed`);
      return out;
    }
    // '~': the corpus only puts them on shared lines, which is not a ptxas lowering.
    const co = `${e.key}'s lines in the corpus (co-attribution, not a ptxas lowering)`;
    const bridge = o.atlasBridge ? this.landed(o.atlasBridge()) : null;
    for (const { mn, exact } of atlasTargets(e)) {
      const plan = atlasLinkPlan(this.m, e, mn, this.atlasDocOf(mn), route, bridge);
      if (!plan) continue;
      push(plan, mn, plan.via === 'pin'
        ? (plan.lands === 'exact' ? `open ${mn} in the atlas, filtered to the heads ptxas lowers ${e.key} to`
          : `open ${mn} in the atlas, filtered to the heads that share ${co}${exact ? `; its probes do not list ${e.key}` : ''}`)
        : plan.via === 'head'
          ? `open ${mn} in the atlas on ${plan.head}, which ${plan.exact ? `ptxas lowers ${e.key} to` : `shares ${co}`}`
            + (plan.hyp ? hyp : plan.exact ? ` (its probes do not list ${e.key}, so it cannot filter to it)` : '')
          : `open ${mn} in the atlas: it cannot filter to ${e.key}, nor show a head ${e.key} goes to`);
    }
    return out;
  }

  setFocus(f) {
    const cur = this.focusEntry;
    if (f && cur && f.side === cur.side && f.key === cur.key) f = null;
    // The row clicked (or let go) stays where it was on screen, and so does the keyboard.
    const anchor = f ? this.anchorOf(f.side, f.key) : cur ? this.anchorOf(cur.side, cur.key) : null;
    const keys = this.host.contains(document.activeElement) && document.activeElement !== this.qEl;
    this.show(Object.assign({}, this.st, { focus: f }), anchor || 'keep');
    if (this.opts.onFocus) this.opts.onFocus(f);
    const at = f || (cur ? { side: cur.side, key: cur.key } : null);
    if (at) this.focusRow(at.side, at.key, keys);
  }
  setQuery(q, defer = false) {
    // Data arriving during a keystroke replaces this input. Save the text
    // immediately so the next render keeps it. Only the column redraw waits.
    const st = this.st;
    if ((st.query || '') !== q) {
      st.query = q;
      this.shut.ptx.clear(); this.shut.sass.clear();
      if (this.opts.onQuery) this.opts.onQuery(q);
    }
    this.lifecycle.cancelTimeout(this.queryTimer);
    if (defer) this.queryTimer = this.lifecycle.timeout(() => { if (this.st === st) this.redraw(); }, 110);
    else this.redraw();
  }
  redraw() {
    if (!this.m || !this.rootEl) { this.render('keep'); return; }
    this.renderCols(this.snapshot());
  }
  toggleGroup(g) {
    const h = this.lists[g.side] && this.lists[g.side].querySelector(`.pm-gh[data-g="${cssEsc(g.key)}"]`);
    const wasOpen = h ? h.getAttribute('aria-expanded') === 'true' : this.open[g.side].has(g.key);
    if (wasOpen) { this.open[g.side].delete(g.key); this.shut[g.side].add(g.key); }
    else { this.open[g.side].add(g.key); this.shut[g.side].delete(g.key); }
    if (this.focusEntry && this.focusEntry.group === g && wasOpen) { this.setFocus(null); return; }
    this.redraw();
    const again = this.lists[g.side].querySelector(`.pm-gh[data-g="${cssEsc(g.key)}"]`);
    if (again) this.rove(g.side, again);
  }
  setFull(on) {
    this.full = on;
    this.render('keep');
  }
  focusFirstMatch() {
    const r = this.lists && (this.lists[this.side].querySelector('.pm-row') || this.lists.ptx.querySelector('.pm-row') || this.lists.sass.querySelector('.pm-row'));
    if (r) r.click();
  }
  revealFocus() {
    const lifecycle = this.lifecycle;
    const e = this.focusEntry;
    if (!e || !this.lists) return;
    const r = this.lists[e.side].querySelector(`.pm-row.focus`);
    if (!r) return;
    lifecycle.frame(() => {
      const list = this.lists[e.side], d = r.nextElementSibling && r.nextElementSibling.classList.contains('pm-detail') ? r.nextElementSibling : null;
      const lr = list.getBoundingClientRect(), rr = r.getBoundingClientRect();
      const bottom = d ? d.getBoundingClientRect().bottom : rr.bottom;
      if (rr.top < lr.top + 4 || bottom > lr.bottom - 4) list.scrollTop += rr.top - lr.top - Math.min(80, lr.height / 5);
    });
  }

  bindList(list, side) {
    const lifecycle = this.lifecycle;
    lifecycle.listen(list, 'mouseover', e => {
      const n = e.target.closest('.pm-row, .pm-gh');
      if (!n || !list.contains(n) || this.byTouch()) return;
      if (this.hotL) this.hotL.set(n);
      else { lifecycle.cancelTimeout(this.hotTimer); this.paintHot(side, n); }
      this.queueTip(e, n, side);
    });
    lifecycle.listen(list, 'mouseout', e => {
      const n = e.target.closest('.pm-row, .pm-gh');
      const to = e.relatedTarget && e.relatedTarget.closest ? e.relatedTarget.closest('.pm-row, .pm-gh') : null;
      if (n && to && list.contains(to)) return;
      if (this.hotL) this.hotL.set(null);
      else { lifecycle.cancelTimeout(this.hotTimer); this.hotTimer = lifecycle.timeout(() => this.paintHot(null), HOVER_GRACE_MS); }
      this.hideTip();
    });
    lifecycle.listen(list, 'focusin', e => {
      const n = e.target.closest('.pm-row, .pm-gh');
      if (n) this.paintHot(side, n);
    });
    lifecycle.listen(list, 'focusout', () => { this.paintHot(null); });
    lifecycle.listen(list, 'keydown', e => this.onListKey(e, side));
  }

  itemOf(side, n) {
    const m = this.m;
    if (n.classList.contains('pm-gh')) return (side === 'ptx' ? m.families : m.mnemonics).find(g => g.key === n.dataset.g) || null;
    return (side === 'ptx' ? m.ptx : m.sass).get(n.dataset.k) || null;
  }

  paintHot(side, n = null) {
    const m = this.m;
    if (!m || !this.lists) return;
    for (const s of ['ptx', 'sass']) {
      const list = this.lists[s];
      if (!list) continue;
      list.classList.remove('has-hot');
      for (const x of list.querySelectorAll('.hot, .lit')) { x.classList.remove('hot', 'lit'); }
    }
    if (!side || !n) return;
    const item = this.itemOf(side, n);
    if (!item) return;
    n.classList.add('hot');
    const other = side === 'ptx' ? 'sass' : 'ptx';
    const list = this.lists[other];
    const lit = litOf(m, item);
    if (!lit.size) return;
    list.classList.add('has-hot');
    const byGroup = new Map();
    for (const r of list.querySelectorAll('.pm-row[data-k]')) {
      const k = r.dataset.k;
      if (!lit.has(k)) continue;
      r.classList.add('lit');
      const pc = r.querySelector('.pc');
      if (pc) pc.textContent = lit.get(k) ? fmtN(lit.get(k)) : '✓';
    }
    const keyOf = other === 'ptx' ? ptxFamily : sassMnemonic;
    for (const [k, v] of lit) byGroup.set(keyOf(k), (byGroup.get(keyOf(k)) || 0) + (v || 0));
    for (const h of list.querySelectorAll('.pm-gh[data-g]')) {
      if (!byGroup.has(h.dataset.g)) continue;
      h.classList.add('lit');
      const pc = h.querySelector('.pc');
      if (pc) pc.textContent = byGroup.get(h.dataset.g) ? fmtN(byGroup.get(h.dataset.g)) : '✓';
    }
  }

  queueTip(ev, n, side) {
    const lifecycle = this.lifecycle;
    lifecycle.cancelTimeout(this.tipTimer);
    if (NO_HOVER() || (ev.target.closest && ev.target.closest('.bd, .pm-ex'))) { this.hideTip(); return; }
    if (this.tipL) {
      // Only a row that has a card takes the latch: an empty one must not warm the page.
      if (this.tipL.value !== n) {
        if (!this.tipHtml(side, n)) { this.tipL.set(null); return; }
        this.tipAt = { x: ev.clientX, y: ev.clientY };
      }
      this.tipL.set(n);
      return;
    }
    this.tipAt = { x: ev.clientX, y: ev.clientY };
    this.tipTimer = lifecycle.timeout(() => this.openTip(n, side), TIP_DELAY_MS);
  }
  openTip(n, side = this.sideOf(n)) {
    if (!n.isConnected || !n.matches(':hover') || n.querySelector('.bd:hover, .pm-ex:hover')) return;
    const html = this.tipHtml(side, n);
    if (!html) return;
    const { x, y } = this.tipAt;
    this.tipEl.innerHTML = html;
    this.tipEl.classList.add('on');
    const w = this.tipEl.offsetWidth, h = this.tipEl.offsetHeight;
    let left = x + 14, top = y + 16;
    if (left + w > innerWidth - 8) left = Math.max(8, x - w - 14);
    if (top + h > innerHeight - 8) top = Math.max(8, y - h - 12);
    this.tipEl.style.left = left + 'px';
    this.tipEl.style.top = top + 'px';
  }
  closeTip() { if (this.tipEl) this.tipEl.classList.remove('on'); }
  hideTip() {
    const lifecycle = this.lifecycle;
    lifecycle.cancelTimeout(this.tipTimer);
    if (this.tipL) this.tipL.set(null);
    this.closeTip();
  }
  sideOf(n) { return this.lists && this.lists.sass && this.lists.sass.contains(n) ? 'sass' : 'ptx'; }
  tipHtml(side, n) {
    const item = this.itemOf(side, n);
    if (!item) return '';
    const e = esc;
    const f = this.focusEntry;
    if (n.dataset.pair && f && item.side !== f.side) {
      const c = counterparts(this.m, f).find(x => x.key === item.key);
      if (!c) return '';
      const [p, h] = f.side === 'ptx' ? [f.key, item.key] : [item.key, f.key];
      const back = c.n && item.total ? c.n / item.total : 0;
      return `<div class="h">${e(p)} → ${e(h)}</div>`
        + (c.n ? `<div class="r">${fmtFull(c.n)} instructions on shared lines: ${fmtPct(c.share)} of ${e(f.key)}'s, ${fmtPct(back)} of ${e(item.key)}'s</div>` : '<div class="r">no corpus line counts this pair</div>')
        + (c.exact ? `<div class="r">✓ ptxas: ${e(lowering(c.exact))}${c.exact.text ? ` · <span class="faint">${e(c.exact.text)}</span>` : ''}</div>` : '')
        + `<div class="r faint">click: focus ${e(item.key)}</div>`;
    }
    if (item.members) {
      const g = item, kind = side === 'ptx' ? 'PTX instruction' : 'head';
      const pv = preview(g, 4);
      return `<div class="h">${e(g.key)}</div><div class="r">${g.members.length} ${kind}${g.members.length === 1 ? '' : 's'} · ${g.total ? `${fmtFull(g.total)} on ${side === 'ptx' ? 'their lines' : 'PTX lines'}` : 'known from the ptxas probes only'}${g.nExact ? ` · ${g.nExact} with a ptxas lowering ✓` : ''}</div>`
        + (pv.length ? `<div class="r">${side === 'ptx' ? 'mostly becomes' : 'mostly from'} ${pv.map(e).join(', ')}</div>` : '')
        + `<div class="r faint">click: ${n.getAttribute('aria-expanded') === 'true' ? 'close' : 'open'}</div>`;
    }
    const x = item;
    const cps = counterparts(this.m, x).slice(0, 3);
    const lines = cps.map(c => `${e(c.key)} <span class="faint">${c.n ? fmtPct(c.share) : ''}${c.exact ? ' ✓ ' + lowering(c.exact) : ''}</span>`);
    const on = this.focusEntry === x;
    return `<div class="h">${e(x.key)}</div>`
      + `<div class="r">${x.total ? `${fmtFull(x.total)} ${side === 'ptx' ? 'SASS instructions on its lines' : 'on PTX lines'}` : 'known from the ptxas probes only'}${x.exact.size ? ` · ✓ ptxas lowers ${side === 'ptx' ? 'it to' : 'to it from'} ${x.exact.size}` : ''}</div>`
      + (lines.length ? `<div class="r">${side === 'ptx' ? '→ ' : '← '}${lines.join(' · ')}</div>` : '')
      + `<div class="r faint">click: ${on ? 'stop focusing' : 'focus'}</div>`;
  }

  // A column's rows, group heads, "all" buttons and a focus's lowerings, less the detail's counterpart list
  // where the layout hides it.
  items(side) {
    const list = this.lists && this.lists[side];
    if (!list) return [];
    const out = [...list.querySelectorAll('.pm-row, .pm-gh, .pm-more, a.pm-ex-row')];
    const pairs = list.querySelector('.pm-d-pairs');
    return pairs && getComputedStyle(pairs).display === 'none' ? out.filter(x => !pairs.contains(x)) : out;
  }
  colShown(side) {
    const col = this.lists && this.lists[side] && this.lists[side].closest('.pm-col');
    return !!col && getComputedStyle(col).display !== 'none';
  }
  rove(side, n) {
    for (const s of ['ptx', 'sass']) {
      if (s !== side) continue;
      for (const x of this.items(s)) if (x.getAttribute('tabindex') === '0' && x !== n) x.setAttribute('tabindex', '-1');
    }
    n.setAttribute('tabindex', '0');
    n.focus({ preventScroll: false });
    n.scrollIntoView({ block: 'nearest' });
  }
  moveInto(side) {
    const items = this.items(side);
    const n = items.find(x => x.getAttribute('tabindex') === '0') || items.find(x => x.classList.contains('focus')) || items[0];
    if (n) this.rove(side, n);
  }
  // `keys`: the keyboard was on the page, so it goes back to the row.
  focusRow(side, key, keys = false) {
    const list = this.lists && this.lists[side];
    const r = list && list.querySelector(`.pm-row[data-k="${cssEsc(key)}"]`);
    if (!r) return;
    for (const x of this.items(side)) if (x !== r) x.setAttribute('tabindex', '-1');
    r.setAttribute('tabindex', '0');
    if (keys) r.focus({ preventScroll: true });
  }
  onListKey(e, side) {
    const n = e.target.closest && e.target.closest('.pm-row, .pm-gh, .pm-more, a.pm-ex-row');
    if (!n || e.altKey || e.ctrlKey || e.metaKey) return;
    const items = this.items(side);
    const i = items.indexOf(n);
    if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) {
      e.preventDefault();
      const j = stepIndex(items.length, i, e.key);
      if (j >= 0 && items[j] !== n) this.rove(side, items[j]);
      return;
    }
    if (n.classList.contains('pm-more')) return;
    if (n.classList.contains('pm-gh')) {
      const open = n.getAttribute('aria-expanded') === 'true';
      if ((e.key === 'ArrowRight' && !open) || (e.key === 'ArrowLeft' && open)) { e.preventDefault(); n.click(); }
      else if (e.key === 'ArrowRight' && open && items[i + 1]) { e.preventDefault(); this.rove(side, items[i + 1]); }
      return;
    }
    if (e.key === 'ArrowLeft') {
      // Out of a focus's detail to its row, else to the group's head.
      const d = n.closest('.pm-detail'), r = d && d.previousElementSibling;
      const g = n.closest('.pm-grp');
      const h = r && r.classList.contains('pm-row') ? r : g && g.querySelector('.pm-gh');
      if (h) { e.preventDefault(); this.rove(side, h); }
    } else if (e.key === 'ArrowRight') {
      const other = side === 'ptx' ? 'sass' : 'ptx';
      if (!this.colShown(other)) return;
      const rows = this.items(other).filter(x => x.classList.contains('pm-row'));
      const lit = rows.find(x => x.classList.contains('lit')) || rows[0];
      if (lit) { e.preventDefault(); this.rove(other, lit); }
    } else if (e.key === ' ') {
      e.preventDefault();
      n.click();
    }
  }
  onKey(e) {
    if (!this.shown() || e.defaultPrevented) return;
    const t = e.target;
    const typing = t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName);
    if (e.key === '/' && !typing && !e.metaKey && !e.ctrlKey && !e.altKey) {
      if (document.querySelector('#opDrawer:not([hidden])')) return;
      e.preventDefault();
      this.qEl && this.qEl.focus();
      this.qEl && this.qEl.select();
      return;
    }
    if (e.key !== 'Escape' || typing) return;
    if (document.querySelector('#opDrawer:not([hidden]), #ptxExPanel[style*="flex"]')) return;
    if (this.focusEntry) { e.preventDefault(); this.setFocus(null); }
    else if (this.full) { e.preventDefault(); this.setFull(false); }
    else if (this.st.query) { e.preventDefault(); if (this.qEl) this.qEl.value = ''; this.setQuery(''); }
  }
}

function stmtEls(text, key) {
  const s = String(text || key);
  const i = s.indexOf(key);
  if (i < 0) return [el('b', null, key), el('span', { class: 'ops' }, ' ' + s)];
  return [s.slice(0, i), el('b', null, key), el('span', { class: 'ops' }, s.slice(i + key.length))];
}
function plainClick(ev) { return ev.button === 0 && !ev.metaKey && !ev.ctrlKey && !ev.shiftKey && !ev.altKey; }
// By where it sits, since a detail can name a key twice and holds "all" buttons of its own.
function stopKey(n) {
  const where = n.closest('.pm-d-pairs') ? 'pairs:' : n.closest('.pm-detail') ? 'detail:' : '';
  if (n.dataset.k != null) return 'k:' + where + n.dataset.k;
  if (n.dataset.g != null) return 'g:' + n.dataset.g;
  const grp = n.closest('.pm-grp');
  return 'm:' + where + (grp ? grp.dataset.g : '');
}
function esc(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;'); }
function cssEsc(s) { return typeof CSS !== 'undefined' && CSS.escape ? CSS.escape(s) : String(s).replace(/["\\]/g, '\\$&'); }

// For tests/js_ptxmap_logic.mjs.
export const _internals = { ptxFamily, sassMnemonic, sassHeadOf, ptxOpcode, oracleStatements, oraclePairs, pairLabel,
  atlasLanding, atlasHeadFor, atlasLinkPlan, atlasHeadPlan, headMods, stopKey, byLowering,
  buildModel, counterparts, litOf, filterGroups, linkedKeys, preview, atlasTargets, barWidth, fmtN, fmtPct, lowering, nameParts, stepIndex,
  GROUP_ROWS, CP_ROWS, EXACT_ROWS };
