export const STATUS_ORDER = ['CONFIRMED', 'measured', 'inferred', 'inherited', 'assumed', 'nvidia', 'unknown', 'unconfirmed'];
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

const pages = new WeakMap();
export function hideTimingLaw(host) { pages.get(host)?.pause(); }
export function showTimingLaw(host, initial, opts) {
  if (!host) return;
  let page = pages.get(host);
  if (!page) {
    page = mountTimingLaw(host, opts);
    pages.set(host, page);
  }
  page.show(initial);
}

function mountTimingLaw(host, opts) {
  host.innerHTML = `<div class="tlaw">
    <div class="tl-filters">
      <select aria-label="Timing architecture"></select>
      <input class="tl-q" type="search" aria-label="Filter timing values" placeholder="Opcode or quantity, e.g. FFMA">
      <button type="button" class="tl-clear">Clear</button>
    </div>
    <div class="tl-filters">
      <label><input class="tl-class" type="checkbox"> Include class-wide values</label>
      <span class="tl-count" role="status"></span>
    </div>
    <div class="tl-scroll"><table>
      <thead><tr><th>Quantity</th><th>Value</th><th>Scope</th></tr></thead>
      <tbody></tbody>
    </table><button type="button" class="tl-more" hidden>Show more values</button></div>
  </div>`;
  const query = host.querySelector('.tl-q'), arch = host.querySelector('select');
  const count = host.querySelector('.tl-count'), cls = host.querySelector('.tl-class');
  const body = host.querySelector('tbody'), more = host.querySelector('.tl-more');
  let rows = [], matches = [], shown = 0, state, request = 0, refinement, timer;
  const get = path => opts.parent.fetch(path).then(r => r.json());
  const word = s => ({CONFIRMED: 'measured', nvidia: 'NVIDIA', unknown: 'unknown'})[s] || s;
  function append() {
    const group = document.createDocumentFragment();
    for (const row of matches.slice(shown, shown + 250)) {
      const tr = document.createElement('tr');
      tr.className = 'tl-row';
      const name = tr.insertCell();
      name.textContent = quantityName(row.path) + (row.label && row.label !== row.path ? ' · ' + row.label : '');
      const path = name.appendChild(document.createElement('div'));
      path.className = 'tl-path';
      path.textContent = row.path;
      const known = row.value != null;
      tr.insertCell().textContent = known
        ? fmtValue(row.value) + (row.unit && row.unit !== 'unit' && row.unit !== 'pipe' ? ' ' + row.unit : '')
        : 'unknown';
      tr.cells[1].classList.toggle('tl-unknown', !known);
      tr.insertCell().textContent = [...new Set(effStatuses(row, refinement).map(word))].join(', ');
      group.append(tr);
      shown++;
    }
    body.append(group);
    more.hidden = shown >= matches.length;
  }
  function draw() {
    matches = rows.filter(row => rowMatches(row, {...state, ...refinement}));
    body.replaceChildren();
    shown = 0;
    append();
    count.textContent = matches.length ? matches.length + ' of ' + rows.length + ' values' : 'No matching values';
  }
  function refine() {
    const op = state.op.trim().toUpperCase(), current = request;
    clearTimeout(timer);
    refinement = null;
    draw();
    if (!/^[A-Z][A-Z0-9_]*(\.[A-Z0-9_]+){0,12}$/.test(op)) return;
    timer = setTimeout(async () => {
      try {
        const data = await get('api/timing_law_op?' + new URLSearchParams({arch: state.arch, op}));
        if (current !== request || state.op.trim().toUpperCase() !== op || !data.ok ||
            data.law.digest !== state.digest) return;
        refinement = {names: new Set(data.names), clsSet: new Set(data.cls),
          eff: Object.fromEntries(Object.entries(data.rows).map(([k, v]) => [k, v.statuses]))};
        draw();
      } catch { /* The direct opcode and quantity matches remain available. */ }
    }, 180);
  }
  async function show(next) {
    state = {...next, op: next.op || '', arch: next.arch || opts.viewerArch};
    query.value = state.op;
    cls.checked = !!state.cls;
    rows = [];
    body.replaceChildren();
    more.hidden = true;
    count.textContent = 'Loading timing values…';
    const current = ++request;
    try {
      const data = await get('api/timing_law?' + new URLSearchParams({arch: state.arch}));
      if (current !== request) return;
      if (!data.ok) throw Error(data.error || 'No timing data.');
      const table = data.archs[state.arch];
      const names = Object.keys(data.archs);
      if (!table) names.unshift(state.arch);
      arch.replaceChildren(...names.map(name => new Option(name, name)));
      arch.value = state.arch;
      if (!table || table.error) throw Error(table?.error || 'No timing data for ' + state.arch);
      rows = table.rows;
      state.digest = data.law.digest;
      refine();
    } catch (e) {
      if (current === request) count.textContent = e.message;
    }
  }
  function update() {
    state.op = query.value;
    state.cls = cls.checked;
    opts.onState(state, false);
    if (rows.length) refine();
  }
  arch.onchange = () => {
    const next = {...state, arch: arch.value};
    opts.onState(next, true);
    show(next);
  };
  cls.onchange = update;
  query.oninput = update;
  more.onclick = append;
  host.querySelector('.tl-clear').onclick = () => {
    query.value = '';
    state.statuses = [];
    cls.checked = false;
    update();
    query.focus();
  };
  return {show, pause() { request++; clearTimeout(timer); }};
}
