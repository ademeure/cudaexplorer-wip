// The cuTile page: Python, TileIR and SASS side by side per kernel, and its pair examples.
import { escapeHtml, lifecycle, lsGet, lsSet, state } from './core.js';
import { buildOpHash, ensureTileir, pushNav, replaceNav } from './nav.js';
import { sassHead } from './ptx.js';
import { sassMnemonic } from './sass_tokens.js';

function stripTileirSrc(t) {
  const s = cutileTileirText(t);
  const i = s.indexOf('//');
  return (i >= 0 ? s.slice(0, i) : s).trim() || s;
}

function cutileTileirText(row) { return row && typeof row === 'object' ? String(row.text || '') : String(row || ''); }

function cutileSassText(row) { return row && typeof row === 'object' ? String(row.text || '') : String(row || ''); }

function cutileTileirOp(row) {
  const value = stripTileirSrc(row);
  const parts = value.split(' = ', 2);
  const rhs = (parts.length === 2 ? parts[1] : value).trim();
  const head = rhs.match(/^([A-Za-z_][A-Za-z0-9_]*)/)?.[1] || rhs.split(/\s+/, 1)[0] || '';
  const fn = rhs.match(/\bfn="([^"]+)"/)?.[1];
  return fn ? `${head}.${fn}` : head;
}

function cutileSassRows(line, arch) {
  const plain = (line?.sass || {})[arch] || [];
  const rich = (line?.sass_rows || {})[arch] || [];
  const rows = (rich.length === plain.length && rich.length) ? rich : plain.map(text => ({ text, addr: null }));
// v4 guarantees address-ascending groups; the sort is defensive for unsorted or addr-less groups.
  return rows.slice().sort((a, b) => {
    const x = parseInt(a?.addr, 16), y = parseInt(b?.addr, 16);
    if (Number.isNaN(x)) return Number.isNaN(y) ? 0 : 1;
    if (Number.isNaN(y)) return -1;
    return x - y;
  });
}

function cutileLineOps(line) { return Array.isArray(line?.tile_ops) ? line.tile_ops : []; }

function cutileSassRowMeta(line, kernelName) {
  const ops = cutileLineOps(line);
  const where = `${kernelName ? kernelName + ' · ' : ''}L${line?.line}`;
  const pill = ops.length === 1 ? `<span class="pl-pill ct-op-pill" title="${escapeHtml(
        `single-op line: every SASS instruction on ${where} is attributable to ${ops[0]}`)}">${escapeHtml(ops[0])}</span>` : '';
  return { pill };
}

function cutileSassRowHtml(value, idx, cls, pill) {
  const text = cutileSassText(value);
  const addr = value && typeof value === 'object' && value.addr != null
    ? `/*${escapeHtml(value.addr)}*/` : `[${idx}]`;
  return `<div class="ct-code-row ct-sass${cls || ''}">`
    + `<span class="ct-code-addr">${addr}</span>${pill || ''}` + `<code>${highlightCutileSass(value)}</code>`
    + `<button type="button" class="sass-search-btn ct-sass-search" data-sass="${escapeHtml(text)}" title="Search the corpus for this instruction, on any registers">⌕</button></div>`;
}

function cutileShortLoc(ref) {
  return String(ref || '').replace(/^.*\//, '');
}

function cutileLineSpans(line) {
  const out = [];
  for (const row of line?.tileir_rows || []) {
    const s = row && row.span;
    if (Array.isArray(s) && s.length === 4 && s[0] === Number(line.line)
        && s[2] === s[0] && Number.isInteger(s[1]) && Number.isInteger(s[3]) && s[1] >= 0 && s[3] > s[1])
      out.push([s[1], s[3]]);
  }
  return out;
}

function cutileSegmentMarkup(text, spans, highlight) {
  const raw = String(text || '');
  const cuts = new Set([0, raw.length]);
  for (const [c0, c1] of spans) {
    cuts.add(Math.max(0, Math.min(raw.length, c0)));
    cuts.add(Math.max(0, Math.min(raw.length, c1)));
  }
  const edges = [...cuts].sort((a, b) => a - b);
  let out = '';
  for (let i = 0; i + 1 < edges.length; i++) {
    const c0 = edges[i], c1 = edges[i + 1];
    const covered = spans.some(([s0, s1]) => s0 <= c0 && c1 <= s1);
    const piece = highlight(raw.slice(c0, c1));
    out += covered ? `<span class="ct-src-seg" data-c0="${c0}" data-c1="${c1}">${piece}</span>` : piece;
  }
  return out;
}

function cutileIrEmptyText(line, sassCount) {
  if (!sassCount) return 'no attributed TileIR';
  const py = String(line?.python || '').trim();
  if (py.startsWith('@')) return 'kernel prologue — launch setup before the first statement';
  return 'no TileIR op here — compiler-scheduled SASS';
}

function cutileSassEmptyText(line) {
  if (!(line?.tileir || []).length) return 'no attributed SASS';
  const py = String(line?.python || '').trim();
  if (py.startsWith('def ') || py.startsWith('@'))
    return 'no SASS here — signature/view setup folds into the kernel prologue';
  return 'no SASS attributed — folded into neighboring statements by -O3';
}

// Hover painting runs on the tooltip layer's clock (KTooltips.latch): 200 ms before the first, then at
// once while the page is warm, so a pointer crossing a list does not flash every row. apply(null) clears.
// Highlights pass { warms: false } so the titles under a lit row keep their delay.
function hoverLatch(apply, { grace = 0, warms = true } = {}) {
  const VT = typeof window !== 'undefined' ? window.KTooltips : null;
  // An element a re-render removed is stale: its delayed paint does nothing and the latch lets it go.
  const stale = v => typeof Element !== 'undefined' && v instanceof Element && !v.isConnected;
  let l = null;
  const guarded = v => {
    if (!stale(v)) { apply(v); return; }
    apply(null);
    const held = l;
    Promise.resolve().then(lifecycle.guard(() => { if (held.value === v) held.now(); }));
  };
  const make = () => {
    if (VT && VT.latch) return VT.latch(guarded, grace, { warms });
    let lit = null;
    return {
      set(v) { v = v == null ? null : v; if (v !== lit) { lit = v; guarded(v); } },
      now() { if (lit !== null) { lit = null; guarded(null); } },
      get value() { return lit; },
      get pending() { return false; },
    };
  };
  l = make();
  return {
    set(v) {
      if (v !== l.value && stale(l.value)) { l.now(); l = make(); }
      l.set(v);
    },
    now: () => l.now(),
    get value() { return l.value; },
    get pending() { return l.pending; },
  };
}
// hoverLatch apply for a painter of one target: clears the one it lit, then lights the next.
function swapPaint(paint) {
  let shown = null;
  return v => {
    if (shown !== null) paint(shown, false);
    shown = v == null ? null : v;
    if (shown !== null) paint(shown, true);
  };
}

function cutileSpanHover(opRow, on) {
  const host = opRow.closest('.ct-linked-row[data-cutile-line]');
  if (!host) return;
  const c0 = Number(opRow.dataset.spanC0), c1 = Number(opRow.dataset.spanC1);
  document.querySelectorAll(
    `.ct-source-row[data-cutile-line="${CSS.escape(host.dataset.cutileLine)}"] .ct-src-seg`,
  ).forEach(seg => {
    const s0 = Number(seg.dataset.c0), s1 = Number(seg.dataset.c1);
    seg.classList.toggle('is-span-hl', on && s0 >= c0 && s1 <= c1);
  });
}

function cutileMarkup(text, regex, classify) {
  const raw = String(text || '');
  let out = '', last = 0;
  regex.lastIndex = 0;
  for (let match; (match = regex.exec(raw)); ) {
    out += escapeHtml(raw.slice(last, match.index));
    const token = match[0];
    out += `<span class="${classify(token)}">${escapeHtml(token)}</span>`;
    last = match.index + token.length;
  }
  return out + escapeHtml(raw.slice(last));
}

function highlightCutilePython(text) {
  return cutileMarkup(
    text,
    /#[^\n]*|@[A-Za-z_][\w.]*|\b(?:def|for|in|if|else|elif|return|while|range|True|False|None|and|or|not)\b|\bct\.[A-Za-z_]\w*|"(?:\\.|[^"])*"|'(?:\\.|[^'])*'/g,
    token => token.startsWith('#') ? 'ct-syn-comment' : token.startsWith('@') ? 'ct-syn-decorator' : token.startsWith('ct.') ? 'ct-syn-api'
      : token.startsWith('"') || token.startsWith("'") ? 'ct-syn-string' : 'ct-syn-keyword'
  );
}

function highlightCutileTileir(text) {
  return cutileMarkup(
    stripTileirSrc(text),
    /%[A-Za-z0-9_.$]+|\b(?:tile_[A-Za-z0-9_]+|raw_binary_arith|unaryop|mma|reduce|load|store|gather|scatter|broadcast|reshape|astype)\b|"(?:\\.|[^"])*"|\b-?(?:0x[0-9a-fA-F]+|\d+(?:\.\d+)?)\b/g,
    token => token.startsWith('%') ? 'ct-syn-value' : token.startsWith('"') ? 'ct-syn-string'
      : /^-?(?:0x|\d)/.test(token) ? 'ct-syn-number' : 'ct-syn-op'
  );
}

function highlightCutileSass(text) {
  return cutileMarkup(
    cutileSassText(text),
    /@!?U?P(?:T|\d+)|\b(?:U?RZ|U?R\d+|U?P(?:T|\d+))\b|\b0x[0-9a-fA-F]+\b|\b[A-Z][A-Z0-9_.]*(?=\s|$)/g,
    token => token.startsWith('@') ? 'ct-syn-pred'
      : /^(?:U?RZ|U?R\d+|U?P(?:T|\d+))$/.test(token) ? 'ct-syn-reg'
      : token.startsWith('0x') ? 'ct-syn-number' : 'ct-syn-sass-op'
  );
}

function cutileArchForKernel(kernel) {
  const archs = kernel.archs || [];
  const preferred = [state.cutileArch, state.arch].filter(Boolean).map(String);
  for (const arch of preferred) { if (archs.includes(arch)) return arch; }
  const base = arch => String(arch || '').replace(/[af]$/, '');
  for (const wanted of preferred.map(base)) {
    const compatible = archs.find(arch => base(arch) === wanted);
    if (compatible) return compatible;
  }
  return archs.find(arch => base(arch) === 'sm_103') || archs[0] || null;
}

function cutileKernelNames() {
  const kernels = state.tileir?.kernels || {};
  const q = String(state.cutileKernelSearch || '').trim().toLowerCase();
  return Object.keys(kernels).sort().filter(name => {
    if (!q) return true;
    const k = kernels[name] || {};
    return name.toLowerCase().includes(q) || String(k.source_file || '').toLowerCase().includes(q)
      || String(k.corpus_source || '').toLowerCase().includes(q);
  });
}

function renderCutileStats() {
  const meta = state.tileir?.meta || {};
  const target = document.getElementById('cutileDatasetStats');
  if (!target) return;
  const archs = Object.keys(meta.archs || {}).length;
  const addressed = Number(meta.sass_rows_with_address || 0);
  target.innerHTML = [
    ['kernels', Number(meta.kernels || 0).toLocaleString()],
    ['TileIR ops', Number(meta.tileir_ops || 0).toLocaleString()],
    ['SASS heads', Number(meta.sass_heads || 0).toLocaleString()],
    ['architectures', archs.toLocaleString()],
  ].map(([label, value]) => `<span class="ct-stat"><b>${value}</b>${label}</span>`).join('')
    + `<span class="ct-lineinfo-badge${addressed ? ' has-addresses' : ''}" title="${escapeHtml(
      addressed ? `${addressed.toLocaleString()} SASS rows retain exact nvdisasm addresses`
        : 'Legacy slice: source-line attribution only. Newly projected v2 maps also keep exact SASS addresses'
    )}">${addressed ? 'address lineinfo' : 'source lineinfo'}</span>` + (meta.lineinfo?.call_site_join
      ? `<span class="ct-lineinfo-badge has-addresses" title="Inlined-helper TileIR ops are re-attributed to their call-site lines by walking final_ir loc chains (map v3). Each carries an &quot;inlined&quot; badge.">call-site join</span>`
      : '');
}

function renderCutilePage() {
  const stats = document.getElementById('cutileDatasetStats');
  if (!stats) return;
  // The first load has no handlers yet. After a switch, both panes still
  // contain the previous SM's results until its replacement is ready.
  const ready = !!state.tileir;
  const mode = state.cutileMode === 'ops' ? 'ops' : 'source';
  state.cutileMode = mode;
  document.querySelectorAll('.cutile-mode-btn').forEach(b => {
    const active = b.dataset.mode === mode;
    b.disabled = !ready;
    b.classList.toggle('active', active);
    b.setAttribute('aria-pressed', String(active));
  });
  document.getElementById('cutileKernelView').hidden = !ready || mode !== 'source';
  document.getElementById('cutileOpsView').hidden = !ready || mode !== 'ops';
  if (!ready) {
    if (state.tileirLoading) return;
    const arch = state.arch;
    stats.textContent = 'Loading cuTile examples…';
    ensureTileir().then(lifecycle.guard(data => {
      if (state.arch !== arch) return;
      if (data) renderCutilePage();
      else stats.textContent = 'Could not load cuTile examples. Reload the viewer to try again.';
    }));
    return;
  }
  bindCutileOnce();
  renderCutileStats();
  if (mode === 'source') renderCutileKernel(); else renderCutileOps();
}

function renderCutileKernel() {
  const T = state.tileir;
  const body = document.getElementById('cutileKernelBody');
  if (!T || !body) return;
  document.querySelector('.cutile-page')?._hoverReset?.();
  const kernels = T.kernels || {};
  const names = cutileKernelNames();
  if (!names.length) { body.innerHTML = '<div class="empty-state"><p>No cuTile kernels.</p></div>'; return; }
  if (!state.cutileKernel || !kernels[state.cutileKernel] || !names.includes(state.cutileKernel))
    state.cutileKernel = names[0];
  const K = kernels[state.cutileKernel];
  const archs = K.archs || [];
  state.cutileArch = cutileArchForKernel(K);

  const kl = document.getElementById('cutileKernelList');
  const shownNames = names.slice(0, 80);
  if (kl) kl.innerHTML = shownNames.map(n => {
    const item = kernels[n] || {};
    return `<button class="cutile-chip cutile-kernel-chip${n === state.cutileKernel ? ' active' : ''}" data-kernel="${escapeHtml(n)}"${item.source_file ? ` title="${escapeHtml(item.source_file)}"` : ''}${n === state.cutileKernel ? ' aria-current="true"' : ''}>${escapeHtml(n)}</button>`;
  }).join('') + (names.length > shownNames.length
    ? `<span class="cutile-more-kernels">+${names.length - shownNames.length} more — refine the filter</span>` : '');
  const pos = document.getElementById('cutileKernelPosition');
  if (pos) pos.textContent = `${names.indexOf(state.cutileKernel) + 1} / ${names.length}`;
  const al = document.getElementById('cutileArchSel');
  if (al) al.innerHTML = archs.map(a =>
    `<button class="cutile-chip cutile-arch-chip${a === state.cutileArch ? ' active' : ''}" data-arch="${escapeHtml(a)}" aria-pressed="${a === state.cutileArch}">${escapeHtml(a)}</button>`).join('');

  const mapped = new Map((K.lines || []).map(line => [Number(line.line), line]));
  let rows = K.lines || [];
  if (state.cutileContext && K.source_lines && Object.keys(K.source_lines).length) {
    rows = Object.entries(K.source_lines).map(([line, python]) =>
      mapped.get(Number(line)) || { line: Number(line), python, tileir: [], tileir_rows: [], sass: {}, sass_rows: {}, });
  }
  rows = [...rows].sort((a, b) => Number(a.line) - Number(b.line));
  if (!rows.length) {
    body.innerHTML = '<div class="empty-state"><p>This kernel has no mapped source lines.</p></div>';
    return;
  }
  if (!rows.some(line => Number(line.line) === Number(state.cutileLine))) {
    const best = rows.find(line => (line.tileir || []).length && ((line.sass || {})[state.cutileArch] || []).length)
      || rows.find(line => (line.tileir || []).length) || rows[0];
    state.cutileLine = Number(best.line);
  }

  const sourceRows = rows.map(line => {
    const sassN = ((line.sass || {})[state.cutileArch] || []).length;
    const mappedClass = (line.tileir || []).length || sassN ? ' is-mapped' : ' is-context';
    const spans = cutileLineSpans(line);
    const codeHtml = spans.length ? cutileSegmentMarkup(line.python || '', spans, highlightCutilePython)
      : highlightCutilePython(line.python || '');
    return `<button class="ct-linked-row ct-source-row${mappedClass}" data-cutile-line="${line.line}" type="button">
      <span class="ct-row-lno">${line.line}</span>
      <code>${codeHtml || '&nbsp;'}</code>
      <span class="ct-row-counts">${(line.tileir || []).length ? `<b>${(line.tileir || []).length}</b> IR` : ''}${sassN ? `<b>${sassN}</b> SASS` : ''}</span>
    </button>`;
  }).join('');
  const tileirRows = rows.map(line => {
    const rich = line.tileir_rows || [];
    const values = line.tileir || [];
    const lineSassN = ((line.sass || {})[state.cutileArch] || []).length;
    const ops = values.map((value, index) => {
      const meta = rich[index] || null;
      const col = meta?.column;
      const span = meta && Array.isArray(meta.span) && meta.span.length === 4 ? meta.span : null;
      const spanAttr = span && span[0] === Number(line.line) && span[2] === span[0] && span[3] > span[1]
        ? ` data-span-c0="${span[1]}" data-span-c1="${span[3]}"` : '';
      const badge = meta?.inlined_from
        ? `<span class="ct-inline-badge" title="${escapeHtml(`Helper body defined at ${meta.inlined_from}. -O3 inlines helpers and the DWARF line table attributes their SASS to this call-site line. The definition line carries no SASS of its own.`)}">⇠ inlined ${escapeHtml(cutileShortLoc(meta.inlined_from))}</span>`
        : '';
      return `<div class="ct-code-row ct-tir"${spanAttr}>${col != null ? `<span class="ct-code-addr">:${col}</span>` : ''}<code>${highlightCutileTileir(value)}</code>${badge}</div>`;
    }).join('') || `<div class="ct-empty">${escapeHtml(cutileIrEmptyText(line, lineSassN))}</div>`;
    return `<div class="ct-linked-row ct-ir-row" data-cutile-line="${line.line}">
      <button type="button" class="ct-group-line ct-line-select" aria-label="Select source line ${line.line}">L${line.line}</button>${ops}
    </div>`;
  }).join('');
  const sassRows = rows.map(line => {
    const values = cutileSassRows(line, state.cutileArch);
    const key = `${state.cutileKernel}|${state.cutileArch}|${line.line}`;
    const limit = state.cutileSassLimits?.get(key) || 80;
    const shown = values.slice(0, limit);
    const rowMeta = cutileSassRowMeta(line, '');
    const code = shown.map((value, idx) =>
      cutileSassRowHtml(value, idx, '', rowMeta.pill)).join('')
      || `<div class="ct-empty">${escapeHtml(cutileSassEmptyText(line))}</div>`;
    const more = values.length > shown.length
      ? `<button class="ct-more-sass" data-cutile-more-line="${line.line}" type="button">show ${Math.min(200, values.length - shown.length).toLocaleString()} more <span>${shown.length.toLocaleString()} / ${values.length.toLocaleString()}</span></button>`
      : '';
    return `<div class="ct-linked-row ct-sass-group" data-cutile-line="${line.line}">
      <button type="button" class="ct-group-line ct-line-select" aria-label="Select source line ${line.line}">L${line.line}</button>${code}${more}
    </div>`;
  }).join('');

  const tileCount = rows.reduce((sum, line) => sum + (line.tileir || []).length, 0);
  const sassCount = rows.reduce((sum, line) => sum + (((line.sass || {})[state.cutileArch] || []).length), 0);
  const src = K.source_file || '';
  body.innerHTML = `<div class="ct-kernel-head">
      <div class="ct-kernel-identity">
        <code class="ct-src" title="${escapeHtml(src)}">${escapeHtml(src.replace(/^.*\//, '') || state.cutileKernel)}</code>
        ${K.corpus_source ? `<span class="ct-source-badge">${escapeHtml(K.corpus_source)}</span>` : ''}
      </div>
      <span class="ct-meta">${rows.length.toLocaleString()} source lines · ${tileCount.toLocaleString()} TileIR · ${sassCount.toLocaleString()} SASS on ${escapeHtml(state.cutileArch)}</span>
    </div>
    <div class="ct-linked-grid" aria-label="Linked Python, TileIR, and SASS source map">
      <section class="ct-pane ct-pane-source">
        <header><span>Python</span><small>${escapeHtml(src || 'source')}</small></header>
        <div class="ct-pane-scroll" data-cutile-pane="source">${sourceRows}</div>
      </section>
      <section class="ct-pane ct-pane-ir">
        <header><span>TileIR</span><small>compiler IR · source columns when available</small></header>
        <div class="ct-pane-scroll" data-cutile-pane="tileir">${tileirRows}</div>
      </section>
      <section class="ct-pane ct-pane-sass">
        <header><span>SASS · ${escapeHtml(state.cutileArch)}</span><small>nvdisasm · addresses when available</small></header>
        <div class="ct-pane-scroll" data-cutile-pane="sass">${sassRows}</div>
      </section>
    </div>`;
  focusCutileLine(state.cutileLine, { scroll: false, nav: false });
}

function cutilePairStat(tileOp, sassOp) { return state.tileir?.pair_stats?.[tileOp]?.[sassOp] || null; }

function cutileConfRank(tileOp, sassOp) {
  const stat = cutilePairStat(tileOp, sassOp);
  if (!stat) return 0;
  if (state.cutileOpsArch && state.cutileOpsArch !== 'all' && stat.arch_confident)
    return Number(stat.arch_confident[state.cutileOpsArch] || 0);
  return Number(stat.confident_hits || 0);
}

// Under an arch filter the chip reflects that arch, not pooled totals; solo_rate has no split and stays
// pooled. null without a filter or on a payload that predates the splits.
function cutileArchScope(stat) {
  const arch = state.cutileOpsArch;
  if (!arch || arch === 'all' || !stat || !stat.arch_counts) return null;
  const total = Number(stat.arch_counts[arch] || 0);
  const confident = Number((stat.arch_confident || {})[arch] || 0);
  return { arch, total, confident,
           ambiguous: Math.max(0, total - confident),
           confidence: total ? confident / total : 0 };
}

// confident_hits counts line groups of <= threshold SASS rows; the rest is -O3 debug-line clustering.
// solo_rate is orthogonal: 1.0 with low confidence means the op owned its line but the line owns a huge cluster.
function renderCutileConfChip(tileOp, sassOp) {
  const stat = cutilePairStat(tileOp, sassOp);
  if (!stat || typeof stat.confidence !== 'number') return '';
  const scope = cutileArchScope(stat);
  if (scope && !scope.total) {
    return `<span class="ct-conf ct-conf-none" title="The counts are pooled from other architectures. Pick 'all architectures' to inspect them.">no ${escapeHtml(scope.arch)} rows</span>`;
  }
  const conf = scope ? scope.confidence : Number(stat.confidence || 0);
  const ch = scope ? scope.confident : Number(stat.confident_hits || 0);
  const ah = scope ? scope.ambiguous : Number(stat.ambiguous_hits || 0);
  const solo = Number(stat.solo_rate || 0);
  const thr = Number(state.tileir?.meta?.correlation?.group_size_threshold || 64);
  const diluted = solo >= 0.99 && conf < 0.5;
  let cls = 'ct-conf-none';
  let label = `clustered ×${ah.toLocaleString()}`;
  if (conf >= 0.5) { cls = 'ct-conf-hi'; label = `exact ×${ch.toLocaleString()}`; }
  else if (ch > 0) { cls = 'ct-conf-mid'; label = `${ch.toLocaleString()} exact · ${ah.toLocaleString()} clustered`; }
  if (diluted) label += ' · ownership exact';
  let hover = `${scope ? `on ${scope.arch}: ` : ''}${Math.round(conf * 100)}% of ${(ch + ah).toLocaleString()} `
    + `observations come from unambiguous (≤${thr}-instruction) line groups. `
    + 'The rest is -O3 debug-line clustering: clustered attribution, not a ' + '1:1 lowering.';
  if (diluted) {
    hover += ` solo_rate ${solo.toFixed(2)} (pooled across architectures): ` + 'ownership exact, set diluted. '
      + 'The tile op was the only op on its source line, so op ownership is ' + 'certain, but the line owns a large SASS cluster.';
  }
  return `<span class="ct-conf ${cls}" title="${escapeHtml(hover)}">${escapeHtml(label)}</span>`;
}

function cutileHonestyNote() {
  const c = state.tileir?.meta?.correlation;
  if (!c || !Number(c.pair_hits)) return '';
  const pct = Math.round(100 * Number(c.confident_pair_hits || 0) / Number(c.pair_hits));
  return `${pct}% of ${Number(c.pair_hits).toLocaleString()} pair observations `
    + `come from unambiguous (≤${Number(c.group_size_threshold || 64)}-instruction) `
    + 'line groups — the rest is -O3 debug-line clustering, so counts read as ' + 'clustered attribution, not 1:1 lowerings '
    + `(${Number(c.ambiguous_only_pairs || 0).toLocaleString()} of `
    + `${Number(c.pairs || 0).toLocaleString()} pairs are clustered-only).`;
}

function renderCutilePairBadge(tileOp, sassOp) {
  const stat = cutilePairStat(tileOp, sassOp);
  if (!stat) return '<span class="px-sub-co"></span>';
  const avg = Number(stat.avg_other_sass || 0);
  let cls = 'px-co-many';
  let label = avg >= 1000 ? `+${(avg / 1000).toFixed(1)}k` : `+${avg.toFixed(1)}`;
  if (avg < 0.2) { cls = 'px-co-solo'; label = 'solo'; }
  else if (avg < 1.2) { cls = 'px-co-near'; }
  else if (avg < 3) { cls = 'px-co-mid'; }
  const title = `${stat.groups.toLocaleString()} source-line groups · on average ${avg.toFixed(2)} other SASS instructions share each group`;
  return `<span class="px-sub-co ${cls}" title="${escapeHtml(title)}">${label}</span>`;
}

function renderCutileQualityBadge(tileOp, sassOp) {
  const stat = cutilePairStat(tileOp, sassOp);
  if (!stat) return '<span class="px-sub-warn"></span>';
  const conf = typeof stat.confidence === 'number' ? Number(stat.confidence) : null;
  if (conf != null) {
    const scope = cutileArchScope(stat);
    if (scope && !scope.total) {
      return `<span class="px-sub-warn warn-hard" title="${escapeHtml(
        `pair not observed on ${scope.arch}: pooled evidence from other architectures only`
      )}">!</span>`;
    }
    const c = scope ? scope.confidence : conf;
    const where = scope ? ` on ${scope.arch}` : '';
    const thr = Number(state.tileir?.meta?.correlation?.group_size_threshold || 64);
    if (c === 0) {
      return `<span class="px-sub-warn warn-hard" title="${escapeHtml(
        `Every observation of this pair${where} comes from a clustered line group (>${thr} SASS instructions on one source line): clustered attribution, not a 1:1 lowering`
      )}">!</span>`;
    }
    if (c < 0.5) {
      return `<span class="px-sub-warn warn-soft" title="${escapeHtml(
        `${Math.round((1 - c) * 100)}% of observations${where} come from clustered (>${thr}-instruction) line groups. Check the examples before treating this as a direct lowering`
      )}">!</span>`;
    }
    return '<span class="px-sub-warn"></span>';
  }
  const rate = Number(stat.ambiguous_rate || 0);
  if (rate >= 0.5 || Number(stat.max_group_sass || 0) > 512) {
    return `<span class="px-sub-warn warn-hard" title="${escapeHtml(
      `${Math.round(rate * 100)}% of examples have >64 SASS instructions on one source line: clustered lineinfo, not a 1:1 lowering`
    )}">!</span>`;
  }
  if (rate > 0 || Number(stat.avg_other_sass || 0) >= 8) {
    return `<span class="px-sub-warn warn-soft" title="Broad source-line attribution. Check the examples before treating this as a direct lowering.">!</span>`;
  }
  return '<span class="px-sub-warn"></span>';
}

function renderCutilePairRow(tileOp, sassOp, count, direction) {
  const sassBase = sassMnemonic(sassOp);
  const name = direction === 'tile' ? `<a class="px-sub-name px-sub-link" href="${buildOpHash(sassBase)}">${escapeHtml(sassOp)}</a>`
    : `<span class="px-sub-name">${escapeHtml(tileOp)}</span>`;
  const stat = cutilePairStat(tileOp, sassOp);
  const rowConf = stat && typeof stat.confidence === 'number'
    ? (cutileArchScope(stat) || { confidence: Number(stat.confidence) }).confidence : null;
  const clustered = rowConf != null && rowConf < 0.5;
  return `<button type="button" class="px-sub-row cutile-pair-row${clustered ? ' is-clustered' : ''}" data-cutile-tile="${escapeHtml(tileOp)}" data-cutile-sass="${escapeHtml(sassOp)}">
    ${name}${renderCutileConfChip(tileOp, sassOp)}${renderCutilePairBadge(tileOp, sassOp)}${renderCutileQualityBadge(tileOp, sassOp)}
    <span class="px-sub-cnt">${Number(count).toLocaleString()}</span>
  </button>`;
}

function renderCutileOps() {
  const T = state.tileir;
  if (!T) return;
  const q = String(state.cutileSearch || '').trim().toLowerCase();
  const archs = Object.keys(T.meta?.archs || {}).sort();
  if (!state.cutileOpsArch || (state.cutileOpsArch !== 'all' && !archs.includes(state.cutileOpsArch)))
    state.cutileOpsArch = 'all';
  const archSel = document.getElementById('cutileOpsArchSel');
  if (archSel) archSel.innerHTML = ['all', ...archs].map(arch =>
    `<button class="cutile-chip cutile-ops-arch${arch === state.cutileOpsArch ? ' active' : ''}" data-ops-arch="${escapeHtml(arch)}" aria-pressed="${arch === state.cutileOpsArch}">${arch === 'all' ? 'all architectures' : escapeHtml(arch)}</button>`).join('');

  const opsView = document.getElementById('cutileOpsView');
  if (opsView) {
    let note = document.getElementById('cutileOpsHonesty');
    if (!note) {
      note = document.createElement('div');
      note.id = 'cutileOpsHonesty';
      note.className = 'ct-honesty';
      opsView.insertBefore(note, opsView.querySelector('.ptx-two-col'));
    }
    const txt = cutileHonestyNote();
    note.textContent = txt;
    note.hidden = !txt;
  }

  const tileMap = state.cutileOpsArch === 'all' ? T.tileir_to_sass : (T.tileir_to_sass_by_arch || {})[state.cutileOpsArch];
  const sassMap = state.cutileOpsArch === 'all' ? T.sass_to_tileir : (T.sass_to_tileir_by_arch || {})[state.cutileOpsArch];
  const sum = m => Object.values(m).reduce((a, b) => a + b, 0);
  const col = (map, direction) => {
    // total sums the filtered pairs, so the "N hits" pill and the sort describe the rendered rows.
    const entries = Object.entries(map || {}).map(([key, pairs]) => {
        const matchingPairs = Object.entries(pairs || {}).filter(([pair]) =>
          !q || key.toLowerCase().includes(q) || pair.toLowerCase().includes(q));
        return { key, pairs, matchingPairs,
                 total: matchingPairs.reduce((a, [, n]) => a + n, 0) };
      }).filter(entry => entry.matchingPairs.length).sort((a, b) => b.total - a.total || a.key.localeCompare(b.key));
    const html = entries.slice(0, 120).map(entry => {
      const ranked = entry.matchingPairs.slice().sort((a, b) => {
        const ca = direction === 'tile' ? cutileConfRank(entry.key, a[0]) : cutileConfRank(a[0], entry.key);
        const cb = direction === 'tile' ? cutileConfRank(entry.key, b[0]) : cutileConfRank(b[0], entry.key);
        return cb - ca || b[1] - a[1] || a[0].localeCompare(b[0]);
      });
      const rows = ranked.slice(0, 12).map(([pair, count]) =>
        direction === 'tile' ? renderCutilePairRow(entry.key, pair, count, direction)
          : renderCutilePairRow(pair, entry.key, count, direction)).join('') + (ranked.length > 12
          ? `<div class="px-sub-row px-more-note">+${ranked.length - 12} more pair${ranked.length === 13 ? '' : 's'} · ${ranked.slice(12).reduce((a, [, n]) => a + n, 0).toLocaleString()} hits</div>`
          : '');
      return `<details class="px-entry cutile-op">
        <summary class="px-head"><span class="px-name ${direction === 'sass' ? 'sass' : 'ptx'}">${escapeHtml(entry.key)}</span><span class="px-total">${entry.total.toLocaleString()} hits</span></summary>
        <div class="px-sub">${rows}</div>
      </details>`;
    }).join('');
    const capNote = entries.length > 120
      ? `<div class="px-list-note">${entries.length - 120} more heads hidden — type to search them</div>` : '';
    return html ? html + capNote : '<div class="empty-state"><p>No matches.</p></div>';
  };
  const t = document.getElementById('cutileBrowseTileir');
  const s = document.getElementById('cutileBrowseSass');
  if (t) t.innerHTML = col(tileMap, 'tile');
  if (s) s.innerHTML = col(sassMap, 'sass');
}

function focusCutileLine(line, { scroll = true, nav = true } = {}) {
  const value = Number(line);
  if (!Number.isFinite(value)) return;
  state.cutileLine = value;
  document.querySelectorAll('.ct-linked-row[data-cutile-line]').forEach(row => {
    const active = Number(row.dataset.cutileLine) === value;
    row.classList.toggle('is-active', active);
    if (active) row.setAttribute('aria-current', 'true');
    else row.removeAttribute('aria-current');
  });
  if (scroll) {
    document.querySelectorAll('.ct-pane-scroll').forEach(pane => {
      const row = pane.querySelector(`.ct-linked-row[data-cutile-line="${CSS.escape(String(value))}"]`);
      if (row) pane.scrollTo({ top: Math.max(0, row.offsetTop - pane.clientHeight / 3), behavior: 'smooth' });
    });
  }
  if (nav) replaceNav();
}

function hoverCutileLine(line, on) {
  document.querySelectorAll(`.ct-linked-row[data-cutile-line="${CSS.escape(String(line))}"]`)
    .forEach(row => row.classList.toggle('is-hover', on));
}

function closeCutilePairExamples(panel, { restoreFocus = true } = {}) {
  if (!panel) return;
  panel.style.display = 'none';
  if (restoreFocus && state.cutileModalReturn?.isConnected) { state.cutileModalReturn.focus(); }
  state.cutileModalReturn = null;
}

function showCutilePairExamples(tileOp, sassOp) {
  const refs = state.tileir?.pair_examples?.[tileOp]?.[sassOp] || [];
  const filtered = state.cutileOpsArch && state.cutileOpsArch !== 'all' ? refs.filter(ref => ref.arch === state.cutileOpsArch) : refs;
  let panel = document.getElementById('cutileExPanel');
  if (!panel) {
    panel = document.createElement('div');
    panel.id = 'cutileExPanel';
    panel.className = 'ptx-ex-panel cutile-ex-panel';
    panel.setAttribute('role', 'dialog');
    panel.setAttribute('aria-modal', 'true');
    panel.setAttribute('aria-labelledby', 'cutileExTitle');
    document.body.appendChild(panel);
    lifecycle.listen(panel, 'click', event => {
      if (event.target === panel || event.target.closest('.ex-close')) {
        closeCutilePairExamples(panel);
        return;
      }
      const expand = event.target.closest('.ct-ex-expand');
      if (expand) {
        const article = expand.closest('.ct-example');
        if (article) {
          const expanded = article.classList.toggle('is-expanded');
          expand.textContent = expanded ? expand.dataset.expandedLabel : expand.dataset.collapsedLabel;
        }
        return;
      }
      const open = event.target.closest('[data-cutile-open-kernel]');
      if (!open) return;
      state.cutileKernel = open.dataset.cutileOpenKernel;
      state.cutileArch = open.dataset.cutileOpenArch;
      state.cutileLine = Number(open.dataset.cutileOpenLine);
      state.cutileMode = 'source';
      closeCutilePairExamples(panel, { restoreFocus: false });
      renderCutilePage();
      focusCutileLine(state.cutileLine, { scroll: true, nav: false });
      pushNav();
    });
  }
  const CT_EX_NEAR = 6;    // ± band around the first target row (PTX-pane parity)
  const CT_EX_CTX = 120;   // far-context render cap either side (groups reach 2989 rows)
  const CT_EX_TCAP = 48;   // extra always-visible target rows kept outside the context
  const exBlocks = filtered.map(ref => {
    const kernel = state.tileir.kernels?.[ref.kernel];
    const line = kernel?.lines?.find(row => Number(row.line) === Number(ref.line));
    if (!kernel || !line) return '';
    const tileRows = (line.tileir || []).map(value => {
      const active = cutileTileirOp(value) === tileOp ? ' is-target' : '';
      return `<div class="ct-ex-code${active}">${highlightCutileTileir(value)}</div>`;
    }).join('');
    const allSass = cutileSassRows(line, ref.arch);
    const rowMeta = cutileSassRowMeta(line, ref.kernel);
    const targetIdxs = [];
    allSass.forEach((value, idx) => { if (sassHead(cutileSassText(value)) === sassOp) targetIdxs.push(idx); });
    const tIdx = targetIdxs.length ? targetIdxs[0] : 0;
    const isNear = idx => Math.abs(idx - tIdx) <= CT_EX_NEAR;
    const inCtx = idx => Math.abs(idx - tIdx) <= CT_EX_CTX;
    const farTargets = new Set(targetIdxs.filter(idx => !inCtx(idx)).slice(0, CT_EX_TCAP));
    let farCount = 0, rendered = 0, shownTargets = 0;
    const sassRows = allSass.map((value, idx) => {
      if (!inCtx(idx) && !farTargets.has(idx)) return '';
      const isTarget = sassHead(cutileSassText(value)) === sassOp;
      rendered += 1;
      if (isTarget) shownTargets += 1;
      const far = !isNear(idx) && !isTarget;
      if (far) farCount += 1;
      return cutileSassRowHtml(value, idx,
        `${isTarget ? ' is-target' : ''}${far ? ' ct-ex-far' : ''}`, rowMeta.pill);
    }).join('');
    const omitted = allSass.length - rendered;
    const omittedTargets = targetIdxs.length - shownTargets;
    const expandBtn = farCount
      ? `<button type="button" class="ct-ex-expand" data-collapsed-label="▸ expand context (+${farCount.toLocaleString()} rows)" data-expanded-label="▾ collapse to ±${CT_EX_NEAR}">▸ expand context (+${farCount.toLocaleString()} rows)</button>`
      : '';
    const footer = omitted > 0
      ? `<div class="ct-ex-omitted">${omitted.toLocaleString()} more attributed rows omitted${omittedTargets ? ` (${omittedTargets.toLocaleString()} matching ${escapeHtml(sassOp)})` : ''} — open the source map for progressive viewing</div>`
      : '';
    const matches = targetIdxs.length
      ? ` · ${targetIdxs.length.toLocaleString()} ${escapeHtml(sassOp)} row${targetIdxs.length === 1 ? '' : 's'}` : '';
    return `<article class="ct-example">
      <header>
        <div><code>${escapeHtml(ref.kernel)}</code><span>${escapeHtml(ref.arch)} · ${escapeHtml((kernel.source_file || '').replace(/^.*\//, ''))}:${ref.line}</span></div>
        <button type="button" class="ct-open-source" data-cutile-open-kernel="${escapeHtml(ref.kernel)}" data-cutile-open-arch="${escapeHtml(ref.arch)}" data-cutile-open-line="${ref.line}">open source map →</button>
      </header>
      <div class="ct-ex-python"><span>Python</span><code>${highlightCutilePython(line.python || '')}</code></div>
      <div class="ct-ex-grid">
        <section><h4>TileIR <small>target highlighted</small></h4>${tileRows}</section>
        <section><h4>SASS <small>${allSass.length.toLocaleString()} attributed${matches} · centered ±${CT_EX_NEAR}</small></h4>${expandBtn}${sassRows}${footer}</section>
      </div>
    </article>`;
  }).filter(Boolean);
  const examples = exBlocks.join('');
  panel.innerHTML = `<div class="ptx-ex-inner cutile-ex-inner">
    <button type="button" class="ex-close" aria-label="Close">×</button>
    <h3 id="cutileExTitle"><code>${escapeHtml(tileOp)}</code> <span class="ex-arrow">→</span> <code>${escapeHtml(sassOp)}</code></h3>
    <p class="ex-hint">${exBlocks.length} deterministic source-line example${exBlocks.length === 1 ? '' : 's'}.
    Each SASS window is centered on the first <code>${escapeHtml(sassOp)}</code> row (±${CT_EX_NEAR} shown;
    “expand context” reveals rows within ±${CT_EX_CTX}; matches beyond that stay visible up to ${CT_EX_TCAP}
    of them, any remainder is counted under the window). Broad groups are evidence of
    debug-line clustering, not a claimed 1:1 lowering.</p>
    ${examples || '<p class="ex-empty">No example for the selected architecture. Choose “all architectures” to inspect the pooled evidence.</p>'}
  </div>`;
  state.cutileModalReturn = document.activeElement;
  panel.style.display = 'flex';
  panel.querySelector('.ex-close')?.focus();
}

function bindCutileOnce() {
  if (state.cutileBound) return;
  const page = document.querySelector('.cutile-page');
  // Set the guard only after the page exists, so a too-early call can retry.
  if (!page) return;
  state.cutileBound = true;
  lifecycle.listen(page, 'click', e => {
    const modeBtn = e.target.closest('.cutile-mode-btn');
    if (modeBtn) { state.cutileMode = modeBtn.dataset.mode; renderCutilePage(); pushNav(); return; }
    const kb = e.target.closest('.cutile-kernel-chip');
    if (kb) { state.cutileKernel = kb.dataset.kernel; state.cutileLine = null; renderCutileKernel(); pushNav(); return; }
    const ab = e.target.closest('.cutile-arch-chip');
    if (ab) { state.cutileArch = ab.dataset.arch; renderCutileKernel(); pushNav(); return; }
    const opArch = e.target.closest('.cutile-ops-arch');
    if (opArch) { state.cutileOpsArch = opArch.dataset.opsArch; renderCutileOps(); replaceNav(); return; }
    const more = e.target.closest('[data-cutile-more-line]');
    if (more) {
      const key = `${state.cutileKernel}|${state.cutileArch}|${more.dataset.cutileMoreLine}`;
      if (!state.cutileSassLimits) state.cutileSassLimits = new Map();
      state.cutileSassLimits.set(key, (state.cutileSassLimits.get(key) || 80) + 200);
      renderCutileKernel();
      focusCutileLine(more.dataset.cutileMoreLine, { scroll: false, nav: false });
      return;
    }
    const linked = e.target.closest('.ct-linked-row[data-cutile-line]');
    if (linked) { focusCutileLine(linked.dataset.cutileLine); return; }
    if (e.target.closest('.px-sub-link')) return;
    const pair = e.target.closest('.cutile-pair-row[data-cutile-tile][data-cutile-sass]');
    if (pair) { showCutilePairExamples(pair.dataset.cutileTile, pair.dataset.cutileSass); return; }
    const prev = e.target.closest('#cutilePrevKernel');
    const next = e.target.closest('#cutileNextKernel');
    if (prev || next) {
      const names = cutileKernelNames();
      const index = names.indexOf(state.cutileKernel);
      const delta = next ? 1 : -1;
      state.cutileKernel = names[(index + delta + names.length) % names.length];
      state.cutileLine = null;
      renderCutileKernel();
      pushNav();
    }
  });
  // A TileIR op lights its source span; a linked row lights every row of its line, so rows of one line
  // hand over with no repaint.
  const spanHover = hoverLatch(swapPaint(cutileSpanHover), { warms: false });
  const lineHover = hoverLatch(swapPaint(hoverCutileLine), { warms: false });
  page._hoverReset = () => { spanHover.now(); lineHover.now(); };
  const cutileHoverAt = el => {
    const on = el && el.closest && page.contains(el) ? el : null;
    const row = on && on.closest('.ct-linked-row[data-cutile-line]');
    spanHover.set(on && on.closest('.ct-tir[data-span-c0]'));
    lineHover.set(row ? row.dataset.cutileLine : null);
  };
  lifecycle.listen(page, 'mouseover', e => cutileHoverAt(e.target));
  lifecycle.listen(page, 'mouseout', e => cutileHoverAt(e.relatedTarget));
  const kernelSearch = document.getElementById('cutileKernelSearch');
  if (kernelSearch) lifecycle.listen(kernelSearch, 'input', () => {
    state.cutileKernelSearch = kernelSearch.value;
    renderCutileKernel();
  });
  const context = document.getElementById('cutileContextToggle');
  if (context) {
    state.cutileContext = lsGet('cutileSourceContext') === '1';
    context.checked = state.cutileContext;
    lifecycle.listen(context, 'change', () => {
      state.cutileContext = context.checked;
      lsSet('cutileSourceContext', context.checked ? '1' : '0');
      renderCutileKernel();
    });
  }
  const search = document.getElementById('cutileSearch');
  if (search) {
    let tmr = null;
    lifecycle.listen(search, 'input', () => {
      state.cutileSearch = search.value;
      if (tmr) lifecycle.cancelTimeout(tmr);
      tmr = lifecycle.timeout(() => { tmr = null; renderCutileOps(); }, 120);
    });
  }
  const toggleAll = open => page.querySelectorAll('#cutileOpsView details').forEach(item => { item.open = open; });
  lifecycle.listen(document.getElementById('cutileExpandAll'), 'click', () => toggleAll(true));
  lifecycle.listen(document.getElementById('cutileCollapseAll'), 'click', () => toggleAll(false));
  lifecycle.listen(document, 'keydown', e => {
    const panel = document.getElementById('cutileExPanel');
    if (!panel || panel.style.display !== 'flex') return;
    if (e.key === 'Escape') {
      closeCutilePairExamples(panel);
    } else if (e.key === 'Tab') {
      const focusable = [...panel.querySelectorAll('button:not([disabled])')];
      if (!focusable.length) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (e.shiftKey && (document.activeElement === first || !panel.contains(document.activeElement))) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    }
  });
}

export { hoverLatch, renderCutilePage, showCutilePairExamples, swapPaint };
