// The atlas's small shared pieces: colours, DOM builders, number formats, prefs, hover timing.

const SVGNS = 'http://www.w3.org/2000/svg';
const AXIS_COLORS = ['#ff7ab6', '#7aa2ff', '#ffd166', '#5ee0b5', '#c792ea', '#ff9166', '#3fe0d0',
  '#a3e635', '#f472b6', '#60a5fa', '#fbbf24', '#34d399', '#e879f9', '#f78c6c', '#93c5fd', '#fca5a5'];
const VALUE_COLORS = ['#7aa2ff', '#ff7ab6', '#ffd166', '#5ee0b5', '#c792ea', '#ff9166', '#3fe0d0',
  '#a3e635', '#f472b6', '#fbbf24', '#60a5fa', '#34d399', '#e879f9', '#f78c6c', '#b4befe', '#fab387',
  '#94e2d5', '#f5c2e7', '#89dceb', '#eba0ac', '#cba6f7', '#a6e3a1'];
const NONE_COLOR = '#4a5568';
const CAT_HUES = {
  'Integer arithmetic': '#7aa2ff', 'Floating-point arithmetic': '#ff7ab6', 'Conversion': '#ffd166',
  'Bitwise / shift / permute': '#c792ea', 'Comparison / select / predicate': '#ff9166',
  'Data movement': '#5ee0b5', 'Load / store': '#3fe0d0', 'Tensor core / tensor memory': '#76ff03',
  'Tensor Memory Access (TMA, Hopper-style UBLK*)': '#a3e635', 'Texture / surface': '#f78c6c',
  'Uniform datapath': '#60a5fa', 'Warp / group / synchronization ops': '#e879f9',
  'Barriers / sync / status': '#fbbf24', 'Control flow': '#f472b6', 'Miscellaneous': '#94a3b8',
  'Other': '#94a3b8',
};
const DIR_COLORS = { w: '#ff9166', r: '#6cb8ff', rw: '#e6a0ff', p: '#ffd166', '-': '#8893a6' };
const ROLE_COLORS = { opcode: '#76ff03', guard: '#a78bfa', reuse: '#3d5a80', opmod: '#5ee0b5',
  reserved: '#3a4254', control: '#3b3552' };
const ROLE_RANK = { opcode: 0, operand: 1, modifier: 2, opmod: 3, reuse: 4, guard: 5, reserved: 6, control: 7 };
const CONTROL_ORDER = ['stall', 'yield', 'wrtdb', 'readb', 'watdb', 'reuse', 'unused'];
const ctlColor = k => (CONTROL_ORDER.indexOf(k) % 2 ? '#2e2a42' : '#4a4266');
// `unused` gets no name.
const CONTROL_SHORT = { stall: 'stall', yield: 'yield', wrtdb: 'write sb', readb: 'read sb', watdb: 'waits', reuse: 'reuse' };
const CTL_OPEN_KEY = 'atlas.ctl.open';
// Off by default here; the embed's host keeps its own (atlas-embed@1 `prefs`, on by default).
const ALL_PATHS_KEY = 'atlas.allPaths';
// The embed (KernelScope's atlas pane) shows every card in one column, in this order, open unless folded
// (EMBED_FOLD_KEY). Each entry: [card, title, the section bar's chip].
const EMBED_CARDS = [['flow', 'Modifiers', 'Modifiers'], ['dataflow', 'Registers', 'Registers'], ['encoding', 'Encoding', 'Encoding'],
  ['operands', 'Operands', 'Operands'], ['ptx', 'PTX bridge', 'PTX'], ['examples', 'Example lines', 'Examples']];
const EMBED_FOLD_KEY = 'atlas.embed.folded';
function foldedOf(raw) {
  let v = null;
  try { v = JSON.parse(raw || '[]'); } catch (_) { v = null; }
  const known = new Set(EMBED_CARDS.map(([k]) => k));
  return new Set(Array.isArray(v) ? v.filter(k => known.has(k)) : []);
}
// The last card whose top reached the bar's foot (`tops` in px, null off the page); -1 above the first.
// At the page's end, the last card on the page: it can never reach the top.
function sectionAt(tops, foot, end = false) {
  let at = -1;
  tops.forEach((t, i) => { if (t != null && (end || t <= foot + 1)) at = i; });
  return at;
}
// Every combination the forms in view can encode, only the ones the corpus printed, or those weighted by rows.
const SIZINGS = [['all', 'all encodings'], ['corpus', 'corpus only'], ['freq', 'by frequency']];
const SCALES = [['balanced', 'log'], ['rows', 'linear']];
// A quick move from one mark to the next never flashes the page undimmed.
const HOVER_GRACE_MS = 140;
// Below this drawing width, reads stack above and below the instruction instead of beside the writes.
const DF_SIDES_MIN = 300;
const el = (tag, props, ...kids) => fill(document.createElement(tag), props, kids);
const sv = (tag, props, ...kids) => fill(document.createElementNS(SVGNS, tag), props, kids);
function fill(e, props, kids) {
  setProps(e, props);
  for (const k of kids.flat(3)) if (k != null && k !== false) e.append(k.nodeType ? k : document.createTextNode(String(k)));
  return e;
}
function setProps(e, props) {
  if (!props) return;
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === 'class') e.setAttribute('class', v);
    else if (k === 'style' && typeof v === 'object') {
      for (const [sk, sv_] of Object.entries(v)) {
        if (sv_ == null) continue;
        if (sk.startsWith('--')) e.style.setProperty(sk, sv_); else e.style[sk] = sv_;
      }
    }
    else if (k.startsWith('on') && typeof v === 'function') e.addEventListener(k.slice(2), v);
    else if (k === 'text') e.textContent = v;
    else if (k === 'dataset') Object.assign(e.dataset, v);
    else e.setAttribute(k, v === true ? '' : v);
  }
}
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
function fmtN(n) {
  n = +n || 0;
  if (n >= 1e7) return Math.round(n / 1e6) + 'M';
  if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
  if (n >= 1e4) return Math.round(n / 1e3) + 'k';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + 'k';
  return String(n);
}
const fmtFull = n => (+n || 0).toLocaleString('en-US');
// A stand-in as wide as any count fmtN prints from 0 to n: fmtN(20000) is "20k" but fmtN(9999) "10.0k",
// so every digit and the point become "0", the wider suffix on a tie.
function widestN(n) {
  return [n, 999, 9999, 999999, 9999999, 999999999].filter(c => c <= n).map(c => fmtN(c).replace(/[0-9.]/g, '0'))
    .reduce((a, b) => (b.length > a.length || (b.length === a.length && b.endsWith('M')) ? b : a), '');
}
function fmtPct(a, b) {
  if (!b) return '0%';
  const p = 100 * a / b;
  return p >= 10 ? p.toFixed(0) + '%' : p >= 1 ? p.toFixed(1) + '%' : p > 0 ? '<1%' : '0%';
}
function mapDiff(m, base) {
  let n = 0;
  for (const [k, v] of m) if (!base || base.get(k) !== v) n++;
  if (base) for (const k of base.keys()) if (!m.has(k)) n++;
  return n;
}
// A rectangle or pointer is in screen px, a style length in the page's (setUiScale, an embed's UI scale).
function uiZoom() {
  const z = typeof document !== 'undefined' ? parseFloat(document.documentElement.style.zoom) : NaN;
  return z > 0 ? z : 1;
}
// While a card is full screen nothing behind it scrolls, the host's own scrolling panels included.
function lockScroll(host) {
  const els = [document.documentElement, document.body];
  for (let p = host.parentElement; p && p !== document.body; p = p.parentElement) {
    if (/(auto|scroll)/.test(getComputedStyle(p).overflowY)) els.push(p);
  }
  const saved = els.map(e => [e, e.style.overflow]);
  for (const e of els) e.style.overflow = 'hidden';
  return saved;
}
function store(key, val) {
  try {
    if (val === undefined) return localStorage.getItem(key);
    if (val === null) localStorage.removeItem(key); else localStorage.setItem(key, val);
  } catch (_) { /* private mode */ }
  return null;
}
const prefOf = (v, opts, dflt) => (opts.some(([k]) => k === v) ? v : dflt);
const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
// set(v) shows v at once with no empty frame between; set(null) clears `ms` later unless a new state comes
// first (a repeated clear keeps the first deadline); now() clears at once.
function hoverLatch(apply, ms = HOVER_GRACE_MS, later = (fn, t) => setTimeout(fn, t), cancel = h => clearTimeout(h)) {
  let cur = null, timer = null;
  const stop = () => { if (timer !== null) { cancel(timer); timer = null; } };
  return {
    set(v) {
      if (v == null) {
        if (cur !== null && timer === null) timer = later(() => { timer = null; cur = null; apply(null); }, ms);
        return;
      }
      stop();
      cur = v;
      apply(v);
    },
    now() {
      stop();
      if (cur !== null) { cur = null; apply(null); }
    },
    get value() { return cur; },
    get pending() { return timer !== null; },
  };
}
// The tooltip layer's timing where the page has it (tooltips.js: 200 ms before the first, then at once
// while warm), the gap between neighbours bridged for HOVER_GRACE_MS; a tap is no hover. Highlights pass
// { warms: false }. Hovers hand in a fresh object per event, so keyOf says when the target is the same.
const hoverKey = v => JSON.stringify(v, (k, x) => (x instanceof Set ? [...x].sort() : x));
function hoverIntent(apply, { warms = true, keyOf = hoverKey, follow = false } = {}) {
  const VT = typeof window !== 'undefined' ? window.KTooltips : null;
  if (!VT || !VT.latch) return hoverLatch(apply);
  const l = VT.latch(apply, HOVER_GRACE_MS, { warms });
  let last = null;
  return {
    set(v) {
      if (v == null) { last = null; l.set(null); return; }
      const k = keyOf(v);
      if (last && last.key === k) {
        if (follow) { Object.assign(last.v, v); if (l.value === last.v) apply(last.v); }
        l.set(last.v);
        return;
      }
      last = { key: k, v };
      l.set(v);
    },
    now() { last = null; l.now(); },
    get value() { return l.value; },
    get pending() { return l.pending; },
  };
}
function mix(hex, amt, base = '#0f141c') {           // hex blend, amt in 0..1 toward hex
  const p = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
  const [a, b] = [p(hex), p(base)];
  return '#' + a.map((x, i) => Math.round(b[i] + (x - b[i]) * amt).toString(16).padStart(2, '0')).join('');
}
// The engine spaces registers (R32, R64 …) to keep widths apart; a reader expects R2, R4 …
function prettyOperand(text) {
  return String(text || '')
    .replace(/\bUR(\d+)\b/g, (m, n) => (+n % 8 === 0 && +n ? 'UR' + (+n / 2) : m))
    .replace(/\bR(\d+)\b/g, (m, n) => (+n % 32 === 0 && +n ? 'R' + (2 * +n / 32) : m));
}
// A classifier entry {kind, w, r} counts registers of one kind in one operand: w written, r read.
function regCount(regs, mode = 'any') {
  let n = 0;
  for (const e of regs || []) n += mode === 'w' ? e.w : mode === 'r' ? e.r : Math.max(e.w, e.r);
  return n;
}
function regCells(regs, mode = 'any') {
  const out = [];
  for (const e of regs || []) for (let i = 0; i < (mode === 'w' ? e.w : mode === 'r' ? e.r : Math.max(e.w, e.r)); i++) out.push(e.kind);
  return out;
}
function regWidthLabel(cells) {
  const n = (cells || []).length;
  if (n <= 1) return '';
  if (new Set(cells).size > 1) return ` · ${n} registers`;
  return cells[0] === 'P' || cells[0] === 'UP' ? ` · ${n} predicates` : ` · ${n * 32}-bit`;
}
function widthWords(cells) {
  const n = (cells || []).length;
  if (!n) return 'no registers';
  if (cells.every(c => c === 'P' || c === 'UP')) return n === 1 ? '1 predicate' : `${n} predicates`;
  return new Set(cells).size > 1 ? `${n} registers` : `${n * 32}-bit`;
}
// " · 32–64-bit" when operand-modifier choices change the width (FFMA2's B: a pair as .F32x2.HI_LO, one as .F32).
function regWidthRange(cells, alts) {
  const ns = [cells.length, ...alts.map(a => a.length)];
  const lo = Math.min(...ns), hi = Math.max(...ns);
  if (lo === hi) return regWidthLabel(cells);
  const all = [...cells, ...alts.flat()];
  if (all.every(c => c === 'P' || c === 'UP')) return ` · ${lo}–${hi} predicates`;
  return new Set(all).size > 1 ? ` · ${lo}–${hi} registers` : ` · ${lo * 32}–${hi * 32}-bit`;
}
const reEsc = v => v.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

export { ALL_PATHS_KEY, AXIS_COLORS, CAT_HUES, CONTROL_ORDER, CONTROL_SHORT, CTL_OPEN_KEY, DF_SIDES_MIN,
  DIR_COLORS, EMBED_CARDS, EMBED_FOLD_KEY, HOVER_GRACE_MS, NONE_COLOR, ROLE_COLORS, ROLE_RANK, SCALES,
  SIZINGS, VALUE_COLORS, clamp, ctlColor, el, esc, fmtFull, fmtN, fmtPct, foldedOf, hoverIntent, hoverKey,
  hoverLatch, lockScroll, mapDiff, mix, prefOf, prettyOperand, reEsc, regCells, regCount, regWidthLabel,
  regWidthRange, sectionAt, store, sv, uiZoom, widestN, widthWords };
