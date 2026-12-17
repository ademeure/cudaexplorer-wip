import { Lifetime } from './lifecycle.mjs';
/* Timing law: every value of the per-arch timing law, one row each, from GET /api/timing_law (viewer/server/
   timing_law.py over sass-isa/timing/table.py) with each value's evidence (timing/law_evidence.json). This
   file only draws; it infers no status. mountTimingLaw(host, opts) -> {show(state), destroy()}; state {arch, op, statuses,
   cls} is the hash's tla: top: tst: tcl:. opts: fetchJson, onState(state, push), viewerArch, theme. */

export const STATUS_ORDER = ['CONFIRMED', 'measured', 'inferred', 'inherited', 'assumed', 'nvidia', 'unknown', 'unconfirmed'];
export const STATUS_WORD = { CONFIRMED: 'CONFIRMED', measured: 'measured', inferred: 'inferred',
  inherited: 'inherited', assumed: 'assumed', nvidia: 'NVIDIA', unknown: 'not measured', unconfirmed: 'not confirmed' };
const STATUS_TIP = {
  CONFIRMED: 'silicon, two rounds or more, positive and negative controls and a noise-shape round',
  measured: 'silicon, without everything CONFIRMED needs (one round, or no noise-shape round)',
  inferred: 'drawn from measured numbers by a stated rule, or a bound: not a measurement of this value',
  inherited: 'copied from another arch (the pipe catalog): not measured on this one',
  assumed: "the pipe catalog's assignment, verified on no arch (op semantics, the frozen catalog, or NCU seeing no issue)",
  nvidia: "NVIDIA's own words (a minimum), not a silicon measurement",
  unknown: 'nobody measured it: no number stands in for it',
  unconfirmed: "the resolver's reading for the filtered opcode could not be fetched: the law item's own status is not the opcode's",
};
const THEME_KEY = 'timingLaw.theme';
const COPY_SVG = '<svg viewBox="0 0 16 16" width="12" height="12" aria-hidden="true"><rect x="5.2" y="5.2" width="8.6" height="8.6" rx="1.6" fill="none" stroke="currentColor" stroke-width="1.4"/><path d="M3 10.8V3.6A1.6 1.6 0 0 1 4.6 2h7.2" fill="none" stroke="currentColor" stroke-width="1.4"/></svg>';

// After view:timing: tla:<arch> top:<opcode or path> tst:<status,...> tcl:1 (class-wide values beside an
// opcode filter). `parts` are already decoded.
export function parseParts(parts) {
  const st = { arch: null, op: '', statuses: [], cls: false };
  for (const p of parts || []) {
    if (p.startsWith('tla:')) st.arch = p.slice(4) || null;
    else if (p.startsWith('top:')) st.op = p.slice(4);
    else if (p.startsWith('tst:')) st.statuses = p.slice(4).split(',').filter(s => STATUS_ORDER.includes(s));
    else if (p.startsWith('tcl:')) st.cls = p.slice(4) === '1';
  }
  return st;
}
// applyHash decodes before it splits, so a '/' in the filter would split the address: it is written as a space.
export function hashParts(st) {
  const out = [];
  if (!st) return out;
  if (st.arch) out.push('tla:' + encodeURIComponent(st.arch));
  const op = String(st.op || '').replace(/\//g, ' ').trim();
  if (op) out.push('top:' + encodeURIComponent(op));
  const ss = STATUS_ORDER.filter(s => (st.statuses || []).includes(s));
  if (ss.length) out.push('tst:' + ss.join(','));
  if (st.cls) out.push('tcl:1');
  return out;
}
export const isTimingPart = p => /^(tla|top|tst|tcl):/.test(p);

// The root and its forms (LDGSTS matches LDGSTS.64), a more specific query (LDGSTS.E.BYPASS matches LDGSTS),
// a wildcard form (U* matches UIADD3), case-blind. The address-width token .E is not in the law's keys, so
// matching drops it from both sides.
const noE = s => s.replace(/\.E(?=\.|$)/g, '');
export function opMatches(ops, q) {
  const Q0 = String(q || '').trim().toUpperCase();
  if (!Q0) return true;
  const Q = noE(Q0);
  for (const raw of ops || []) {
    const r = String(raw).toUpperCase(), o = noE(r);
    if (o === Q || o.startsWith(Q + '.') || Q.startsWith(o + '.')) return true;
    if (r.endsWith('*') && (Q0.startsWith(r.slice(0, -1)) || Q.startsWith(o.slice(0, -1)))) return true;
  }
  return false;
}
// When the row names no tag that is exactly the query: the broader tags it is admitted by (F2F or U* for
// F2F.F64), else the more specific ones (IMNMX.U32 for IMNMX), so a row says whose value it shows.
export function otherForms(ops, q) {
  const Q = String(q || '').trim().toUpperCase();
  if (!Q) return [];
  const more = [], broader = [];
  for (const raw of ops || []) {
    const o = String(raw).toUpperCase();
    if (o === Q) return [];
    if (Q.startsWith(o + '.') || (o.endsWith('*') && Q.startsWith(o.slice(0, -1)))) broader.push(String(raw));
    else if (o.startsWith(Q + '.')) more.push(String(raw));
  }
  return broader.length ? broader : more;
}
// At word boundaries: LDG finds release.values.LDG and IADD3|LDG|address, not LDGSTS.
export function pathMatches(path, label, q) {
  const s = String(q || '').trim();
  if (!s) return true;
  const esc = s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const re = new RegExp('(^|[.|\\[\\]#_ ])' + esc + '($|[.|\\[\\]#_ ])', 'i');
  return re.test(String(path || '')) || re.test(String(label || ''));
}
// The resolver's statuses for the filtered opcode where it gave them (f.eff from /api/timing_law_op), else the row's own.
export function effStatuses(row, f) {
  const e = f && f.eff && f.eff[row.path];
  return e && e.length ? e : [row.status];
}
export function rowMatches(row, f) {
  const ss = (f && f.statuses) || [];
  if (ss.length && !effStatuses(row, f).some(s => ss.includes(s))) return false;
  const q = String((f && f.op) || '').trim();
  if (!q) return true;
  if (opMatches(row.ops, q) || pathMatches(row.path, row.label, q)) return true;
  // The readable name too, as whole words: "issue rate", "HFMA2 latency".
  const words = new RegExp('(^|\\W)' + q.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '($|\\W)', 'i');
  if (words.test(quantityName(row.path))) return true;
  // The opcode's unit values and, with the class toggle, its class-wide values: never "every opless row".
  if (f && f.names && f.names.has(row.path)) return true;
  return !!(f && f.cls && f.clsSet && f.clsSet.has(row.path));
}

// Readable names for law.json paths. The table shows the path below the name for cross-reference.
const NAMED = {
  'issue.per_cycle': 'Issue rate', 'issue.dual_issue': 'Dual issue',
  'issue.gap_stall1_y0': 'Issue gap at stall 1 with yield', 'issue.gap_stall1_y1': 'Issue gap at stall 1 without yield',
  'forward.same': 'Dependent latency within a pipe', 'forward.cross': 'Dependent latency across pipes',
  'forward.to_xu': 'Dependent latency into the XU pipe',
  'predicate.guard': 'Predicate latency to a guard', 'predicate.data': 'Predicate latency to a data input',
  'banks.count': 'Register banks', 'banks.conflict_cycles_per_extra_read': 'Bank conflict cost per extra read',
};
const FIELDS = {
  lat: 'latency within its pipe', latx: 'latency across pipes', latf: 'latency to far consumers',
  pipe: 'pipe', peak: 'peak rate', units: 'execution units', busy: 'pipe busy time', cadence: 'issue cadence',
};
const RELEASES = { values: 'result release', read_values: 'source read release', fixed_values: 'barrier release' };
export function quantityName(path) {
  const p = String(path || '');
  if (NAMED[p]) return NAMED[p];
  let m = /^fixed_overrides\.values\.(.+)\.(lat|latx|latf)$/.exec(p);
  if (m) return `${m[1]} ${FIELDS[m[2]]}`;
  m = /^release\.(values|read_values|fixed_values)\.(.+)$/.exec(p);
  if (m) return `${m[2]} ${RELEASES[m[1]]}`;
  m = /^(?:catalog|pipe_map)\[([^\]]+)\]\.rate_forms\.(.+)$/.exec(p);
  if (m) return `${m[2]} rate`;
  m = /^(?:catalog|pipe_map)\[([^\]]+)\]\.(\w+)$/.exec(p);
  if (m) return `${m[1]} ${FIELDS[m[2]] || m[2].replace(/_/g, ' ')}`;
  m = /^units\.(\w+)\.(.+)$/.exec(p);
  if (m) return `${m[1]} unit ${m[2].replace(/[._]/g, ' ')}`;
  return p.replace(/[._]/g, ' ');
}

export function fmtValue(v) {
  if (v == null) return '—';
  if (Array.isArray(v)) return v.map(fmtValue).join(' / ');
  if (typeof v === 'boolean') return v ? 'yes' : 'no';
  if (typeof v === 'number') return Number.isInteger(v) ? String(v) : String(+v.toFixed(4));
  return String(v);
}
// The resolver's `holds` (what resolve / guard_read give each opcode, producer and form, by status) as one line and its hover.
export function holdsText(row, holds, max = 6) {
  const gs = holds || (row && row.holds) || [];
  if (!gs.length) return null;
  const reader = row && row.rk && row.rk.reader;
  const valueOf = g => (typeof g.value === 'number' && row && typeof row.value === 'number' && g.value !== row.value ? ` (${g.value} cy)` : '');
  const short = c => (reader && c !== reader && c.startsWith(reader + '.') ? c.slice(reader.length) : c);
  const parts = [], lines = [];
  gs.forEach((g, gi) => {
    const w = STATUS_WORD[g.status] || g.status;
    if (g.pairs) {
      const ps = Object.entries(g.pairs);
      const bare = ps.every(([, cs]) => cs.length === 1 && cs[0] === reader);
      const same = ps.every(([, cs]) => JSON.stringify(cs) === JSON.stringify(ps[0][1]));
      const item = ([p, cs]) => (bare ? p : `${p} → ${cs.map(short).join(', ')}`);
      const npairs = ps.reduce((n, [, cs]) => n + cs.length, 0);
      const more = ps.length > max ? ` +${ps.length - max}` : '';
      const names = ps.slice(0, max).map(([p]) => p).join(', ');
      let line;
      if (bare) line = `after ${names}${more}`;
      else if (same) line = `after ${names}${more} into ${ps[0][1].map(short).join(', ')}`;
      else if (gi > 0 && npairs > max) line = `for the other ${npairs} producer–form pairs`;
      else line = `after ${ps.slice(0, max).map(item).join('; ')}${more}`;
      parts.push(`${w}${valueOf(g)} ${line}`);
      lines.push(`${w}${valueOf(g)}${g.reason ? ` (${g.reason})` : ''} after ${ps.map(item).join(bare ? ', ' : '; ')}`);
    } else if (row && row.rk && row.rk.kind === 'pair') {
      // A pair's consumer positions (<ctx><slot>h<half>), as pair_readiness reads them, each with its cycles.
      const fs = g.forms || [];
      const v = typeof g.value === 'number' ? ` ${g.value} cy` : '';
      parts.push(`${w}${v} at ${fs.slice(0, max).join(', ')}${fs.length > max ? ` +${fs.length - max}` : ''}`);
      lines.push(`${w}${v} at ${fs.join(', ')}`);
    } else {
      const fs = g.forms || [];
      const differs = gs.some(x => x.value !== g.value) || (row && row.value !== undefined && g.value !== row.value);
      const un = g.unit || (row && row.unit) || '';
      const v = typeof g.value === 'number' && differs ? ` (${g.value}${un ? ' ' + un : ''})` : '';
      parts.push(`${fs.slice(0, max).join(', ')}${fs.length > max ? ` +${fs.length - max}` : ''} ${w}${v}`);
      lines.push(`${w}${v}: ${fs.join(', ')}`);
    }
  });
  return { text: parts.join(' · '), title: 'what the resolver gives each opcode, producer and form this value speaks for:\n' + lines.join('\n') };
}

function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  if (props) {
    for (const [k, v] of Object.entries(props)) {
      if (v == null || v === false) continue;
      if (k === 'class') n.className = v;
      else if (k === 'dataset') Object.assign(n.dataset, v);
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
const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
function lsGet(k) { try { return localStorage.getItem(k); } catch (_) { return null; } }
function lsSet(k, v) { try { localStorage.setItem(k, v); } catch (_) { /* blocked storage: this page only */ } }
const gpuShort = g => String(g || '').replace(/\s*\(.*\)$/, '').replace(/ Blackwell$/, '');

// A value's evidence: its own where the sidecar gives it one, else its scope's (the section or unit it sits in).
function evidenceOf(row, scopes) {
  const sc = (scopes && scopes[row.scope]) || {};
  const src = row.source || sc.source || {};
  return { src, note: row.note || null, rounds: row.rounds != null ? row.rounds : sc.rounds,
    roundsDetail: row.rounds_detail || sc.rounds_detail || null };
}

// The table is built once per arch; a filter only hides rows.
function rowHtml(row, i, data) {
  const ev = evidenceOf(row, data.scopes);
  const eff = data.eff && data.eff[row.path];
  const segs = String(row.path).split(/(?<=[.\]|])/);
  const pathHtml = `<span class="tl-sec-part">${esc(segs[0])}</span>${esc(segs.slice(1).join(''))}`;
  const name = quantityName(row.path);
  const ops = (row.ops || []).slice(0, 8).map(o => `<span class="tl-op">${esc(o)}</span>`).join('')
    + ((row.ops || []).length > 8 ? `<span class="tl-op more" title="${esc(row.ops.join(', '))}">+${row.ops.length - 8}</span>` : '');
  const label = row.label ? `<div class="tl-label"${row.cond ? ` title="${esc(row.cond)}"` : ''}>${esc(row.label)}</div>` : '';
  const cls = !(row.ops || []).length ? '<span class="tl-op cls" title="a class-wide value: it holds for every op its section covers">class</span>' : '';
  const st = row.status;
  const gate = row.gate ? ` <span class="tl-gate" title="${esc(row.gate)}">⚑</span>` : '';
  const chip = s => `<span class="tl-st st-${esc(s)}" title="${esc(STATUS_TIP[s] || '')}">${esc(STATUS_WORD[s] || s)}</span>`;
  const differs = eff && (eff.statuses.length > 1 || eff.statuses[0] !== st);
  const lawSt = row.law ? row.law.status : st;
  const other = (!eff || eff.error) && data.op ? otherForms(row.ops, data.op) : [];
  const failed = eff && eff.error
    ? `<div class="tl-own" title="the resolver's reading for ${esc(data.op)} failed: ${esc(eff.error)}">law item: ${esc(STATUS_WORD[lawSt] || lawSt)}</div>`
      + (other.length ? `<div class="tl-own">for ${esc(other.slice(0, 2).join(', '))}${other.length > 2 ? ' …' : ''}, not ${esc(data.op)}</div>` : '')
    : null;
  const stHtml = failed ? eff.statuses.map(chip).join(' ') + failed : eff
    ? eff.statuses.map(chip).join(' ') + (differs || row.law ? `<div class="tl-own" title="the law item's own status; the resolver's for ${esc(data.op || 'this opcode')} is shown">law item: ${esc(STATUS_WORD[lawSt] || lawSt)}</div>` : '')
    : chip(st) + (row.law && row.law.status !== st ? `<div class="tl-own" title="the law item's own status; the resolver's reading is shown">law item: ${esc(STATUS_WORD[row.law.status] || row.law.status)}</div>` : '')
      + (other.length ? `<div class="tl-own" title="this row is about ${esc(other.join(', '))}; the resolver was not asked about ${esc(data.op)} for it">for ${esc(other.slice(0, 2).join(', '))}${other.length > 2 ? ' …' : ''}, not ${esc(data.op)}</div>` : '');
  const effOk = eff && !eff.error;
  const hl = effOk && eff.unread ? null : holdsText(row, effOk ? eff.holds : null);
  const holds = hl ? `<div class="tl-holds${effOk ? ' op' : ''}" title="${esc(hl.title)}">${effOk ? esc(data.op) + ': ' : 'holds: '}${esc(hl.text)}</div>` : '';
  const tipEv = [ev.src.method ? 'how: ' + ev.src.method : null, ev.note, row.what].filter(Boolean).join('\n\n');
  const who = [gpuShort(ev.src.gpu), ev.src.date].filter(Boolean).join(' · ');
  const how = ev.src.method ? `<div class="tl-how">${esc(ev.src.method)}</div>` : '';
  const rounds = [ev.rounds != null ? `<b>${esc(ev.rounds)}</b>` : '',
    row.noise ? `<span class="tl-badge" title="${esc(row.noise)} noise-shape round${row.noise === 1 ? '' : 's'} (half occupancy beside noise warps, or beside hammers) hold it">noise ×${esc(row.noise)}</span>` : '',
    row.load ? '<span class="tl-badge" title="holds at 1-10 warps per SMSP and beside every hammer, two rounds">load</span>' : '']
    .filter(Boolean).join(' ');
  // Under an opcode filter, the resolver's reading for exactly that opcode.
  const effVals = effOk && Array.isArray(eff.values) ? eff.values : null;
  const shown = effVals && effVals.length === 1 ? effVals[0] : row.value;
  const val = effVals && effVals.length > 1 ? effVals.map(fmtValue).join(' · ') : fmtValue(shown);
  const long = typeof shown === 'string' && shown.length > 40;
  // The law's own words where the page shows the resolver's reading.
  const own = row.law ? row.law.value : row.value;
  const lawVal = JSON.stringify(own) !== JSON.stringify(shown) || (effVals && effVals.length > 1) ? own : undefined;
  const sub = row.raw !== undefined && row.raw !== null && !effVals
    ? `<div class="tl-raw" title="what the law writes; nobody measured it, so no number stands in">the law writes ${esc(fmtValue(row.raw))}</div>`
    : lawVal !== undefined ? `<div class="tl-raw" title="the law item's own value; the resolver's is shown">law: ${esc(fmtValue(lawVal))}</div>` : '';
  const unread = effOk ? eff.unread : row.unread;
  // A one-warp interval is not the rule's per-SM rate.
  const unitShown = effVals && effVals.length === 1 && typeof effVals[0] === 'number' && eff.holds && eff.holds[0]
    && eff.holds[0].unit ? eff.holds[0].unit : row.unit;
  const unreadHtml = unread ? `<div class="tl-unread" title="${esc(unread)}">${/no form of this rule/.test(unread) ? 'no form reads this' : 'not read by resolve()'}</div>` : '';
  return `<tr class="tl-row" data-i="${i}">`
    + `<td class="tl-c-path"><button type="button" class="tl-exp" data-exp="${i}" aria-expanded="false" title="all of its evidence">▸</button>`
    + `<div class="tl-name">${esc(name)}</div><div class="tl-path">${pathHtml}</div>${label}<div class="tl-ops">${cls}${ops}</div>${holds}</td>`
    + `<td class="tl-c-val${long ? ' long' : typeof shown === 'string' ? ' str' : ''}" title="${esc(val)}">${esc(long ? val.slice(0, 40) + '…' : val)}${sub}</td>`
    + `<td class="tl-c-unit">${esc(unitShown || '')}</td>`
    + `<td class="tl-c-st">${stHtml}${gate}${unreadHtml}</td>`
    + `<td class="tl-c-ev" title="${esc(tipEv)}"><div class="tl-who">${esc(who)}</div>${how}</td>`
    + `<td class="tl-c-rd">${rounds}</td></tr>`;
}

function detailHtml(row, data) {
  const ev = evidenceOf(row, data.scopes);
  const kv = (k, v, mono) => (v == null || v === '' ? '' : `<div class="tl-kv"><span class="k">${esc(k)}</span><span class="v${mono ? ' mono' : ''}">${v}</span></div>`);
  const j = x => esc(typeof x === 'string' ? x : JSON.stringify(x, null, 1));
  const copyable = s => `<code>${esc(s)}</code> <button type="button" class="tl-copy" data-copy-text="${esc(s)}" title="copy" aria-label="copy">${COPY_SVG}</button>`;
  const sc = (data.scopes && data.scopes[row.load]) || null;
  return [
    kv('path', copyable(row.path), true),
    kv('opcodes', (row.ops || []).length ? esc(row.ops.join(', ')) : 'class-wide (every op its section covers)'),
    kv('holds', row.holds ? esc(holdsText(row).title).replace(/\n/g, '<br>') : ''),
    kv('gpu', esc(ev.src.gpu || '')),
    kv('how', esc(ev.src.method || '')),
    kv('date', esc(ev.src.date || '')),
    kv('note', esc(ev.note || '')),
    kv('what', esc(row.what || '')),
    kv('status rule', esc(row.gate || '')),
    kv('derived from', row.from ? esc([].concat(row.from).join(', ')) + (row.rule ? ' — ' + esc(row.rule) : '') : ''),
    kv('rounds', ev.rounds != null ? esc(ev.rounds) : ''),
    kv('by round', esc(ev.roundsDetail || '')),
    kv('noise rounds', row.noise ? esc(`${row.noise} noise-shape round${row.noise === 1 ? '' : 's'} hold it`) : ''),
    kv('under load', sc && sc.load ? esc(sc.load_note || 'holds at 1-10 warps per SMSP and beside every hammer, two rounds') : ''),
    kv('producers', row.producers ? j(row.producers) : '', true),
    kv('controls', row.controls ? j(row.controls) : '', true),
    kv('spellings', row.spellings ? j(row.spellings) : '', true),
    kv('catalog', esc(row.catalog_status || '')),
  ].join('');
}

// One controller per host, owning its requests and remounts.
const pages = new WeakMap();
export function hideTimingLaw(host) { pages.get(host)?.pause(); }
export function showTimingLaw(host, state, opts, entered) {
  if (!host) return;
  const previous = pages.get(host);
  const page = previous || mountTimingLaw(host, opts);
  page.show(state);
  if (previous && entered) page.refresh();
}
export function mountTimingLaw(host, opts = {}) {
  const lifecycle = new Lifetime(host, opts.parent || null);
  const begin = channel => {
    const attempt = lifecycle.attempt(channel);
    return () => attempt.current() && root.parentNode === host;
  };
  const fetchJson = opts.fetchJson || (url => lifecycle.fetch(url, { headers: { Accept: 'application/json' } }).then(r => r.json()));
  const answers = new Map();
  let summary = null;
  let st = { arch: null, op: '', statuses: [], cls: false };
  let data = null;
  let opStat = null;
  const opCache = new Map();
  let effPaths = new Set();
  let pathIndex = new Map();
  let trs = [];
  let secTrs = {};
  const theme = () => opts.theme || lsGet(THEME_KEY) || 'dark';

  const root = el('div', { class: 'tlaw', 'data-theme': theme() });
  host.replaceChildren(root);
  const head = el('div', { class: 'tl-head' });
  const tabs = el('div', { class: 'tl-tabs', role: 'tablist', 'aria-label': 'architecture' });
  const cov = el('div', { class: 'tl-cov' });
  const input = el('input', { type: 'search', class: 'tl-q', placeholder: 'opcode (LDGSTS, IADD3.X) or path (guard, lsu_pairs)',
    'aria-label': 'filter by opcode or path', spellcheck: 'false', autocomplete: 'off' });
  const clsBox = el('input', { type: 'checkbox', class: 'tl-cls' });
  const clsLab = el('label', { class: 'tl-cls-lab', title: 'with an opcode filter, also show the values that hold for every op of a class (forward.same, predicate.guard, ...)' },
    clsBox, ' include class-wide values');
  const chips = el('div', { class: 'tl-chips', role: 'group', 'aria-label': 'status' });
  const count = el('span', { class: 'tl-count faint' });
  const clear = el('button', { type: 'button', class: 'tl-clear', title: 'clear the filters' }, 'Clear');
  const filters = el('div', { class: 'tl-filters' }, input, clsLab, chips, count, clear);
  const msg = el('div', { class: 'tl-msg', hidden: true });
  const opErr = el('div', { class: 'tl-opfail', role: 'status', hidden: true });
  const tbody = el('tbody');
  const table = el('table', { class: 'tl-table' },
    el('colgroup', null, ['c-path', 'c-val', 'c-unit', 'c-st', 'c-ev', 'c-rd'].map(c => el('col', { class: c }))),
    el('thead', null, el('tr', null, ['Quantity', 'Value', 'Unit', 'Status', 'Evidence', 'Rounds']
      .map((h, k) => el('th', { class: 'tl-h' + k, scope: 'col', title: [
        'what the value is, its path in law.json (a pipe-map rule is named by its first form) and what it applies to',
        'the value (— : nobody measured it)', 'its unit', 'how it was established',
        'the GPU and the date it was measured on, and how',
        'rounds, and the noise-shape and load rounds that hold it'][k] }, h)))),
    tbody);
  const box = el('div', { class: 'tl-box' }, table);
  root.append(head, tabs, cov, filters, opErr, msg, box);

  function drawHead() {
    const d = summary;
    const toggle = el('button', { type: 'button', class: 'tl-theme', title: 'light or dark page',
      onclick: () => { const t = root.dataset.theme === 'light' ? 'dark' : 'light'; root.dataset.theme = t; lsSet(THEME_KEY, t); } }, '◐');
    head.replaceChildren(
      el('div', { class: 'tl-title' }, el('h2', null, 'Timing law'), toggle),
      el('p', { class: 'tl-lead' }, 'Every value of the per-arch timing law, one row each: its unit, how it was established, and the GPU, date, method and rounds behind it. Open a row (▸) for all of its evidence. ',
        el('span', { class: 'faint' }, 'Live from ', el('code', null, 'sass-isa/timing/law.json'),
          d && d.law ? ` · law ${String(d.law.digest).slice(0, 12)}` : '')));
  }

  function drawTabs() {
    const d = summary;
    tabs.replaceChildren(...((d && d.law && d.law.archs) || []).map(a => {
      const s = d.archs[a] || {};
      const on = a === st.arch;
      return el('button', { type: 'button', role: 'tab', class: 'tl-tab' + (on ? ' on' : ''), 'aria-selected': String(on),
        title: `${s.silicon || ''} · ${s.rows_n || 0} values`,
        onclick: () => { if (a !== st.arch) set({ arch: a }, true); } },
      el('b', null, a), el('span', { class: 'faint' }, ` ${s.rows_n || 0}`));
    }));
  }

  // The arch's silicon and calibration, and why no evidence shows when the sidecar does not fit this law.
  function drawSilicon() {
    const d = summary;
    if (!d || !st.arch || !d.archs[st.arch]) { cov.replaceChildren(); return; }
    const s = d.archs[st.arch];
    const evErr = d.evidence && d.evidence.error;
    const silicon = el('div', { class: 'tl-silicon' }, el('b', null, st.arch), ' ', s.silicon || '', el('span', { class: 'faint' }, ` · calibration ${s.calibration || '?'}`));
    if (evErr) cov.replaceChildren(silicon, el('div', { class: 'tl-cov-none faint' }, `No per-value evidence: ${evErr}.`));
    else cov.replaceChildren(silicon);
  }

  function drawChips() {
    // Counts within the opcode filter, the status filter aside: what a chip would add.
    const counts = {};
    const f = Object.assign({ op: st.op, cls: st.cls, statuses: [], eff: effMap() }, opSets());
    for (const r of (data && data.rows) || []) {
      if (rowMatches(r, f)) for (const s of effStatuses(r, f)) counts[s] = (counts[s] || 0) + 1;
    }
    chips.replaceChildren(...STATUS_ORDER.filter(s => counts[s] || st.statuses.includes(s)).map(s => {
      const on = st.statuses.includes(s);
      return el('button', { type: 'button', class: `tl-chip st-${s}` + (on ? ' on' : ''), 'aria-pressed': String(on), title: STATUS_TIP[s],
        onclick: () => set({ statuses: on ? st.statuses.filter(x => x !== s) : [...st.statuses, s] }) },
      STATUS_WORD[s], el('span', { class: 'n' }, String(counts[s] || 0)));
    }));
  }

  const normOp = q => String(q || '').trim().toUpperCase();
  const OP_RE = /^[A-Z][A-Z0-9_]*(\.[A-Z0-9_]+){0,12}$/;
  const opNow = () => !!(opStat && data && opStat.arch === st.arch && opStat.op === normOp(st.op));
  function opSets() {
    if (!opNow() || opStat.error) return {};
    return { names: new Set(opStat.names || []), clsSet: new Set(opStat.cls || []) };
  }
  function effMap() {
    const r = effRows();
    if (!r) return null;
    const m = {};
    for (const [p, x] of Object.entries(r)) m[p] = x.statuses;
    return m;
  }
  // A failed op route marks every row the resolver speaks to "not confirmed" for the opcode, never its own status.
  function effRows() {
    if (!opNow()) return null;
    if (!opStat.error) return opStat.rows;
    if (!opStat.failRows) {
      opStat.failRows = {};
      for (const r of data.rows) {
        if ((r.rk || r.ak) && opMatches(r.ops, opStat.op)) {
          opStat.failRows[r.path] = { statuses: ['unconfirmed'], values: null, holds: null, error: opStat.error };
        }
      }
    }
    return opStat.failRows;
  }
  function drawOpErr() {
    const bad = opNow() && opStat.error;
    opErr.hidden = !bad;
    opErr.textContent = bad ? `The resolver's reading for ${opStat.op} could not be fetched (${opStat.error}). `
      + 'The rows it speaks to say "not confirmed" instead of a status, and the unit and class-wide values it gives '
      + `${opStat.op} are not listed. It is asked again when the filter changes or the page is opened again.` : '';
  }
  function build() {
    trs = []; secTrs = {}; pathIndex = new Map();
    if (data) { data.eff = effRows(); data.op = normOp(st.op); }
    effPaths = new Set(Object.keys((data && data.eff) || {}));
    const q0 = normOp(st.op);
    if (data && q0) for (const r of data.rows) if (otherForms(r.ops, q0).length) effPaths.add(r.path);
    const rows = (data && data.rows) || [];
    rows.forEach((r, i) => pathIndex.set(r.path, i));
    let html = '', sec = null;
    rows.forEach((r, i) => {
      const s = r.origin === 'catalog' ? 'catalog' : r.section;
      if (s !== sec) {
        sec = s;
        const sc = (data.scopes || {})[s] || {};
        const title = s === 'catalog' ? 'the pipe catalog (schemas/<arch>/pipes.json): the resolver\'s pipe and rate for forms the pipe map does not name; not the law'
          : [sc.source && sc.source.gpu, sc.source && sc.source.method ? 'how: ' + sc.source.method : null].filter(Boolean).join('\n\n');
        html += `<tr class="tl-sec" data-sec="${esc(s)}"><th colspan="6" title="${esc(title)}">${esc(s === 'catalog' ? 'catalog — schemas/' + st.arch + '/pipes.json, for forms the pipe map does not name' : s)}`
          + (sc.status ? ` <span class="tl-sec-st">section status</span> <span class="tl-st st-${esc(sc.status)}" title="the section's own status; a row's own may differ">${esc(STATUS_WORD[sc.status] || sc.status)}</span>` : '') + '</th></tr>';
      }
      html += rowHtml(r, i, data);
    });
    tbody.innerHTML = html;
    for (const tr of tbody.children) {
      if (tr.classList.contains('tl-sec')) secTrs[tr.dataset.sec] = tr;
      else trs[+tr.dataset.i] = tr;
    }
  }

  function filter() {
    const rows = (data && data.rows) || [];
    const shownSec = {};
    let n = 0;
    const f = Object.assign({}, st, { eff: effMap() }, opSets());
    rows.forEach((r, i) => {
      const ok = rowMatches(r, f);
      const tr = trs[i];
      if (!tr) return;
      tr.hidden = !ok;
      const nx = tr.nextElementSibling;
      if (nx && nx.classList.contains('tl-detail')) nx.hidden = !ok;
      if (ok) { n++; shownSec[r.origin === 'catalog' ? 'catalog' : r.section] = true; }
    });
    for (const [s, tr] of Object.entries(secTrs)) tr.hidden = !shownSec[s];
    count.textContent = `${n} of ${rows.length} values`;
    msg.hidden = n > 0 || !rows.length;
    if (!n && rows.length) msg.textContent = st.op ? `No value of ${st.arch} names ${st.op}${st.statuses.length ? ' with those statuses' : ''}. `
      + (st.cls ? '' : 'Class-wide values hold for every op of their class: tick "include class-wide values" to see them.') : 'No value has those statuses.';
    clear.disabled = !st.op && !st.statuses.length && !st.cls;
    drawOpErr();
  }

  function set(patch, push) {
    // A typed filter not yet applied goes with any other change, so the redraw never puts the old query back.
    if (qTimer) {
      lifecycle.cancelTimeout(qTimer);
      qTimer = null;
      if (!('op' in patch)) patch = Object.assign({ op: input.value.trim() }, patch);
    }
    controller.show(Object.assign({}, st, patch), true, !!push);
  }

  // The resolver's own status for the filtered opcode on the rows it speaks to, shown in place of the row's.
  function fetchOps() {
    const op = normOp(st.op), arch = st.arch, current = begin('op');
    if (!op || !OP_RE.test(op) || !summary || !arch) { if (opStat) { opStat = null; restyle(); drawChips(); filter(); drawOpErr(); } return; }
    const key = `${summary.stamp || summary.law.digest}|${arch}|${op}`;
    let p = opCache.get(key);
    if (!p) {
      p = fetchJson(`api/timing_law_op?arch=${encodeURIComponent(arch)}&op=${encodeURIComponent(op)}`);
      opCache.set(key, p);
    }
    Promise.resolve(p).then(d => {
      if (!current()) return;
      if (!d || d.ok === false) { fail((d && d.error) || 'no answer'); return; }
      if (d.law && summary.law && d.law.digest !== summary.law.digest) { opCache.delete(key); refresh(); return; }
      opStat = { arch, op, digest: d.law && d.law.digest, rows: d.rows || {}, names: d.names || [], cls: d.cls || [] };
      restyle(); drawChips(); filter(); drawOpErr();
    }).catch(e => {
      if (current()) fail(String((e && e.message) || e || 'no answer'));
      else if (opCache.get(key) === p) opCache.delete(key);
    });
    function fail(why) {
      opCache.delete(key);
      opStat = { arch, op, error: why };
      restyle(); drawChips(); filter(); drawOpErr();
    }
  }

  function restyle() {
    if (!data) return;
    data.eff = effRows(); data.op = normOp(st.op);
    const now = new Set(Object.keys(data.eff || {}));
    const q = normOp(st.op);
    for (const r of data.rows) if (q && otherForms(r.ops, q).length) now.add(r.path);
    for (const p of new Set([...effPaths, ...now])) {
      const i = pathIndex.get(p);
      const tr = i == null ? null : trs[i];
      if (!tr) continue;
      const hidden = tr.hidden;
      const t = document.createElement('tbody');
      t.innerHTML = rowHtml(data.rows[i], i, data);
      const fresh = t.firstElementChild;
      fresh.hidden = hidden;
      const exp = tr.querySelector('.tl-exp');
      if (exp && exp.getAttribute('aria-expanded') === 'true') {
        const b = fresh.querySelector('.tl-exp');
        b.setAttribute('aria-expanded', 'true'); b.textContent = '▾';
      }
      tr.replaceWith(fresh);
      trs[i] = fresh;
    }
    effPaths = now;
  }

  // Re-entering the page asks afresh and redraws if the law or its evidence changed (its stamp).
  function refresh() {
    if (!lifecycle.alive || !summary || !st.arch) return;
    if (opStat && opStat.error && st.op) fetchOps();
    const arch = st.arch, current = begin('law');
    Promise.resolve(fetchJson(`api/timing_law?arch=${encodeURIComponent(arch)}`)).then(d => {
      if (!current() || arch !== st.arch || !d || d.ok === false) return;
      if (d.stamp && summary && d.stamp === summary.stamp) return;
      lifecycle.invalidate('op');
      answers.clear(); opCache.clear(); opStat = null; drawOpErr();
      answers.set(arch, d);
      summary = d;
      render(d);
      if (st.op) fetchOps();
    }).catch(() => {});
  }

  function syncControls() {
    // A filter still being typed stays in the box: the pending timer applies it.
    if (!qTimer && input.value !== st.op) input.value = st.op;
    clsBox.checked = !!st.cls;
  }

  function rowsFor(d, a) {
    const x = d && d.archs && d.archs[a];
    return x && x.rows ? x : null;
  }
  function render(d) {
    const a = d.archs[st.arch];
    data = { rows: a.rows || [], scopes: a.scopes || {} };
    drawHead(); drawTabs(); drawSilicon(); drawChips(); syncControls();
    build(); filter();
    if (a.error) { msg.hidden = false; msg.textContent = `The ${st.arch} law does not read here: ${a.error}`; }
    if (st.op && !opNow()) fetchOps();
  }
  function load(missing) {
    if (!lifecycle.alive) return;
    const current = begin('law');
    lifecycle.invalidate('op');
    const arch = st.arch || opts.viewerArch || null;
    let p = arch ? answers.get(arch) : null;
    if (!p) {
      p = fetchJson('api/timing_law' + (arch ? `?arch=${encodeURIComponent(arch)}` : ''));
      if (arch) answers.set(arch, p);
    }
    msg.hidden = false;
    msg.textContent = 'Loading the timing law…';
    Promise.resolve(p).then(d => {
      if (!current()) return;
      if (!d || d.ok === false) {
        if (arch) answers.delete(arch);
        msg.textContent = `The timing law is unavailable: ${(d && d.error) || 'no answer'}`;
        return;
      }
      summary = d;
      const archs = (d.law && d.law.archs) || [];
      for (const a of archs) if (rowsFor(d, a) && !answers.has(a)) answers.set(a, d);
      if (!archs.includes(st.arch)) {
        // No arch asked for, or one the law lacks: the viewer's SM if the law holds it, else the first.
        const next = archs.includes(opts.viewerArch) ? opts.viewerArch : archs[0];
        const want = st.arch;
        if (!next) { msg.textContent = 'The timing law holds no arch.'; return; }
        st = Object.assign({}, st, { arch: next });
        if (opts.onState) opts.onState(Object.assign({}, st), false);
        if (rowsFor(d, next)) render(d); else load(want);
        if (want) note(`No timing law for ${want}: showing ${next}.`);
        return;
      }
      if (!rowsFor(d, st.arch)) { answers.delete(st.arch); load(missing); return; }
      render(d);
      if (missing) note(`No timing law for ${missing}: showing ${st.arch}.`);
      else note('');
    }).catch(e => {
      if (!current()) return;
      if (arch) answers.delete(arch);
      msg.hidden = false;
      msg.textContent = `The timing law is unavailable: ${e && e.message ? e.message : e}`;
    });
  }

  function note(text) {
    let n = root.querySelector('.tl-note');
    if (!n && !text) return;
    if (!n) { n = el('div', { class: 'tl-note', role: 'status' }); root.insertBefore(n, cov); }
    n.textContent = text;
    n.hidden = !text;
  }

  let qTimer = null;
  lifecycle.listen(input, 'input', () => {
    lifecycle.cancelTimeout(qTimer);
    qTimer = lifecycle.timeout(() => { qTimer = null; set({ op: input.value.trim() }); }, 120);
  });
  lifecycle.listen(input, 'keydown', e => { if (e.key === 'Escape' && input.value) { input.value = ''; set({ op: '' }); } });
  lifecycle.listen(clsBox, 'change', () => set({ cls: clsBox.checked }));
  lifecycle.listen(clear, 'click', () => set({ op: '', statuses: [], cls: false }));
  function copy(text, btn) {
    const done = () => { btn.classList.add('ok'); lifecycle.timeout(() => btn.classList.remove('ok'), 900); };
    if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(lifecycle.guard(done), () => {});
    else {
      const ta = el('textarea', null, text);
      document.body.append(ta); ta.select();
      try { document.execCommand('copy'); done(); } catch (_) { /* nothing to do */ }
      ta.remove();
    }
  }
  lifecycle.listen(tbody, 'click', e => {
    const b = e.target.closest('button');
    if (!b) return;
    if (b.dataset.copyText != null) {
      copy(b.dataset.copyText, b);
    } else if (b.dataset.exp != null) {
      const i = +b.dataset.exp;
      const tr = trs[i];
      const open = b.getAttribute('aria-expanded') === 'true';
      const nx = tr.nextElementSibling;
      if (open) {
        if (nx && nx.classList.contains('tl-detail')) nx.remove();
        b.setAttribute('aria-expanded', 'false'); b.textContent = '▸';
      } else {
        const d = el('tr', { class: 'tl-detail' }, el('td', { colspan: '6', html: detailHtml(data.rows[i], data) }));
        tr.after(d);
        b.setAttribute('aria-expanded', 'true'); b.textContent = '▾';
      }
    }
  });

  const controller = {
    show(next, notify = false, push = false) {
      if (!lifecycle.alive) return;
      // A filter typed but not yet applied wins over a state that arrives meanwhile for the same arch.
      const typed = qTimer ? input.value.trim() : null;
      lifecycle.cancelTimeout(qTimer); qTimer = null;
      const n = Object.assign({ arch: null, op: '', statuses: [], cls: false }, next || {});
      if (typed !== null && (!n.arch || n.arch === st.arch) && typed !== n.op) {
        n.op = typed;
        notify = true;
      }
      const archChanged = n.arch !== st.arch || !data;
      const opChanged = normOp(n.op) !== normOp(st.op);
      st = n;
      if (notify && opts.onState) opts.onState(Object.assign({}, st), push);
      if (archChanged) load();
      else {
        if (opChanged) restyle();
        drawTabs(); drawChips(); syncControls(); filter();
        if (opChanged) fetchOps();
      }
    },
    // A changed law shows without a reload when the reader comes back.
    refresh,
    state: () => Object.assign({}, st),
    pause() { lifecycle.invalidate('law'); lifecycle.invalidate('op'); lifecycle.cancelTimeout(qTimer); qTimer = null; },
    destroy() {
      lifecycle.close();
      lifecycle.invalidate('law'); lifecycle.invalidate('op');
      lifecycle.cancelTimeout(qTimer);
      if (pages.get(host) === controller) pages.delete(host);
      if (root.parentNode === host) root.remove();
    },
  };
  lifecycle.own(() => controller.destroy());
  pages.set(host, controller);
  return controller;
}

export const _internals = { parseParts, hashParts, opMatches, otherForms, pathMatches, rowMatches, effStatuses, holdsText, fmtValue,
  quantityName, evidenceOf, rowHtml, detailHtml, STATUS_WORD, STATUS_ORDER };
