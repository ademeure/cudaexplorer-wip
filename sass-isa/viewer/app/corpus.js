// Corpus search: scope, query patterns, cross-pane highlights and the search form.
import { escapeHtml, lifecycle, lsGet, lsRemove, lsSet, state } from './core.js';
import { _applyingNavHash, copyWithFlash, currentNavHash, pushNav, switchView } from './nav.js';
import { displayArch, switchArch } from './arch.js';
import { bindCorpusKeys, clearCorpusHot, handleFacetClick, onCorpusHover, openHeadInAtlas, openKernelBody,
  openSearchKernelFullscreen, renderCorpusLanding, runCorpusSearch, toggleKernel } from './results.js';
import { handleJumpChipClick, handlePaneToggleClick, handleSassPinClick, onKernelHover, sassIdxForPtxLine,
  sassIdxForSrcKey, srcKey } from './kernel.js';
import { onVizToggleChange } from './ptx.js';
import { openLineInstr, openSearchKernelInstr } from './xray.js';

// Declared before corpusState, whose initializer calls loadVizPrefs(). `srccode`, not `srctext`:
// viz.srctext is the per-kernel source map.
const VIZ_DEFAULTS = { blocks: true, deps: true, ctrl: true, live: true,
                       lineinfo: true, srccode: true };
function loadVizPrefs() {
  try {
    const raw = lsGet('sassViz.prefs');
    if (raw) {
      const saved = JSON.parse(raw);
      const out = { ...VIZ_DEFAULTS };
      // Retired layers may linger in old localStorage.
      for (const k of Object.keys(VIZ_DEFAULTS)) if (k in saved) out[k] = !!saved[k];
      return out;
    }
  } catch (_) {}
  return { ...VIZ_DEFAULTS };
}
function saveVizPrefs() {
  lsSet('sassViz.prefs', JSON.stringify(corpusState.viz));
}

const corpusState = {
  inited: false,
  meta: null,
  scope: 'selected',
  query: '',
  queryB: '',
  ptx: 'either',
  src: 'either',
  dep: 'either',
  stall: 'any,any,any,any',
  hasSrcIndex: false,
  nocase: true,
  arch: '',
  offset: 0,
  limit: 100,
  lastResp: null,
  expanded: new Set(),
  kernelCache: new Map(),
  viz: loadVizPrefs(),
  analysisCache: new Map(),
  pendingFocus: null,  // { kid, addr } a search glass asked to open once results land
  // Off skips server recovery work (ctrl=0).
  showCtrl: lsGet('corpusSearch.showCtrl') !== '0',
  // Windows merge server-side.
  exCtx: lsGet('corpusSearch.exCtx') === '1',
  fileRe: '',
  dirRe: '',
  namesCache: new Map(),
  nameOnly: false,
  atlasIndex: new Map(),
  atlasDocs: new Map(),
  facetView: null,
  facetOpen: { op: false, head: false, src: false },
  fillHashEntry: false,
};

// A corpus kernel is its SM and its id (an All SMs page lists kernels of every SM), so caches, expanded
// cards and element ids key on both, and every element that names a kernel carries data-kid and data-arch.
function kernelKey(arch, id) { return `${arch || ''}:${id}`; }
function kernelBodyId(arch, id) { return `skr-body-${arch || 'sm'}-${id}`; }
function kernelBodyEl(k) { return k ? document.getElementById(kernelBodyId(k.arch, k.id)) : null; }
function kernelCardEl(k) {
  return k ? document.querySelector(`.search-kernel[data-kid="${k.id}"][data-arch="${CSS.escape(k.arch || '')}"]`) : null;
}
function kernelOf(el) {
  const id = el ? parseInt(el.dataset.kid, 10) : NaN;
  return Number.isFinite(id) ? { id, arch: el.dataset.arch || '' } : null;
}

function corpusScopeArch() { return corpusState.scope === 'all' ? '' : (state.arch || ''); }
function updateCorpusScopeUI() {
  const scope = document.getElementById('corpusArchScope');
  if (scope && scope.value !== corpusState.scope) scope.value = corpusState.scope;
  const selected = scope?.querySelector('option[value="selected"]');
  if (selected) selected.textContent = `Selected SM (${displayArch(state.arch)})`;
  const label = document.getElementById('searchArchLabel');
  if (label) label.textContent = corpusState.scope === 'all' ? 'all indexed SMs' : displayArch(state.arch);
  // Name filters are per member: grey them out under All SMs so a stale value cannot silently do nothing.
  const namesBar = document.getElementById('corpusNamesBar');
  if (namesBar) {
    const off = corpusState.scope === 'all';
    namesBar.classList.toggle('search-names-disabled', off);
    for (const inp of namesBar.querySelectorAll('input')) inp.disabled = off;
    const hint = document.getElementById('corpusNamesHint');
    if (hint) hint.textContent = off ? 'Selected SM only — switch scope to use name filters' : 'Selected SM only';
  }
}
function resetCorpusForArch() {
  corpusState.arch = corpusScopeArch();
  corpusState.meta = null;
  corpusState.hasSrcIndex = false;
  corpusState.offset = 0;
  corpusState.lastResp = null;
  corpusState.expanded.clear();
  corpusState.kernelCache.clear();
  corpusState.analysisCache.clear();
  lifecycle.advance('corpus');
  const results = document.getElementById('searchResults');
  const pager = document.getElementById('searchPager');
  const status = document.getElementById('searchStatus');
  clearCorpusHot();
  results?.classList.remove('skr-busy');
  updateCorpusScopeUI();
  renderCorpusLanding(`Search ${
      corpusState.scope === 'all' ? 'all indexed SM corpora' : `${escapeHtml(displayArch(state.arch))}'s corpus`
    }.`);
  if (pager) pager.innerHTML = '';
  if (status) status.textContent = '';
  return corpusState.inited ? loadCorpusMeta() : Promise.resolve();
}

// The search page's lead names only what this corpus carries: a corpus of cubins alone has no PTX or
// source to open (index.html starts with the gallery's words, for a meta that fails).
function searchLeadText(ptxKernels, srcKernels) {
  const has = [srcKernels > 0 && 'CUDA kernels', ptxKernels > 0 && 'PTX examples'].filter(Boolean);
  return has.length ? `Find a SASS instruction in ${has.join(' and ')}. Open a result to compare the code with its machine instructions.`
    : 'Find a SASS instruction in compiled kernels.';
}

function loadCorpusMeta() {
  const selectedArch = state.arch;
  const scope = corpusState.scope;
  const arch = corpusScopeArch();
  const seq = lifecycle.advance('corpusMeta');
  const stat = document.getElementById('searchCorpusStat');
  if (stat) stat.textContent = arch ? `loading ${displayArch(arch)} index…` : 'loading all SM indexes…';
  const metaUrl = arch ? `/api/corpus_meta?arch=${encodeURIComponent(arch)}` : '/api/corpus_meta';
  return lifecycle.fetch(metaUrl).then(lifecycle.guard(r => r.json())).then(lifecycle.guard(d => {
      if (seq !== lifecycle.version('corpusMeta') || selectedArch !== state.arch || scope !== corpusState.scope) return;
      corpusState.meta = d && d.ok ? d.meta : null;
      const nSrc = (d && d.ok && Number.isFinite(d.src_kernels)) ? d.src_kernels : 0;
      corpusState.hasSrcIndex = nSrc > 0;
      const lead = document.getElementById('searchLead');
      if (lead) lead.textContent = searchLeadText(Number(corpusState.meta?.ptx_kernels) || 0, nSrc);
      syncCorpusFilterSummary();
      const srcOpt = document.getElementById('corpusSrcOpt');
      if (srcOpt) srcOpt.hidden = !corpusState.hasSrcIndex;
      if (!stat) return;
      if (d && d.ok && d.meta) {
        const m = d.meta;
        stat.textContent =
          `${(m.instructions || 0).toLocaleString()} instructions · ` +
          `${(m.kernels || 0).toLocaleString()} kernels`;
        if (!m.example_heads && !m.families) stat.textContent += ` · ${(m.cubins_ok || 0).toLocaleString()} cubins`;
        if (nSrc > 0)
          stat.textContent += ` · ${nSrc.toLocaleString()} with CUDA source`;
        if (!d.rg) stat.textContent += ' — ⚠ ripgrep missing on server';
      } else { stat.textContent = 'corpus search is not available for this architecture'; }
    })).catch(lifecycle.guard(() => {
      if (seq === lifecycle.version('corpusMeta') && stat)
        stat.textContent = 'corpus metadata request failed';
    }));
}

// "Search same SASS": every metacharacter escaped, and registers (with a .reuse suffix) optionally
// normalised to `\w+` so the search finds the op on any registers.
function escapeRegexForSearch(s) { return String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }

function stripSassDecoration(sass) {
  let s = String(sass || '').trim();
  s = s.replace(/;\s*$/, '');
  s = s.replace(/^@!?U?P\w+\s+/, '');
  return s.trim();
}

// Tokenise on register boundaries before escaping so `\w+` is never escaped.
function sassToSearchRegex(sass, normReg) {
  const body = stripSassDecoration(sass);
  if (!normReg) return escapeRegexForSearch(body);
  // A bare \w+ stops at the dot and could not match a `.reuse` register. A plain group, not (?:…): the
  // index's prefilter refuses any `(?`, and the fallback measured 1.3-4.6x slower for the same answer.
  const RE = /\b(?:U?R|U?P)\d+(?:\.reuse)?\b/g;
  let out = '';
  let last = 0, m;
  while ((m = RE.exec(body)) !== null) {
    out += escapeRegexForSearch(body.slice(last, m.index)) + '\\w+(\\.reuse)?';
    last = m.index + m[0].length;
  }
  out += escapeRegexForSearch(body.slice(last));
  return out;
}

// The entry point every search glass calls. `focus` ({kid, addr}) auto-opens that kernel at that line.
function searchSameSass(sass, opts) {
  opts = opts || {};
  const inp = document.getElementById('corpusSearch');
  if (!inp) return;
  const norm = (opts.normReg != null) ? opts.normReg : true;
  const regex = sassToSearchRegex(sass, norm);
  if (!regex) return;
  const cameFrom = state.view;
  switchView('search');
  // This pushed entry is filled in by the search below (fillHashEntry), so Back returns to the instruction.
  corpusState.query = '';
  if (cameFrom !== 'search') { pushNav(); corpusState.fillHashEntry = true; }
  initCorpusSearch();
  // An instruction affordance belongs to the selected architecture, even after an all-SM query.
  if (!opts.allArchs && corpusState.scope !== 'selected') {
    corpusState.scope = 'selected';
    resetCorpusForArch();
  }
  inp.value = regex;
  for (const id of ['corpusSearchB', 'corpusDirFilter', 'corpusFileFilter']) {
    const el = document.getElementById(id);
    if (el) el.value = '';
  }
  corpusState.pendingFocus = opts.focus || null;
  runCorpusSearch(0);
  document.getElementById('view-search')
    ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// With no result row showing that kernel, a standalone host row is synthesised.
function openKernelInSearch(kid, addr, arch) {
  if (!Number.isFinite(kid)) return;
  const k = { id: kid, arch: arch || state.arch || '' };
  switchView('search');
  initCorpusSearch();
  const resultsEl = document.getElementById('searchResults');
  let host = kernelCardEl(k);
  if (!host && resultsEl) {
    const a = escapeHtml(k.arch);
    const div = document.createElement('div');
    div.innerHTML =
      `<div class="search-kernel search-kernel-standalone" data-kid="${kid}" data-arch="${a}">
         <div class="skr-head" data-kid="${kid}" data-arch="${a}">
           <span class="skr-caret">▶</span>
           <span class="skr-standalone-lbl">kernel #${kid}</span>
         </div>
         <div class="skr-examples"></div>
         <div class="skr-body" id="${escapeHtml(kernelBodyId(k.arch, kid))}"></div>
       </div>`;
    host = div.firstElementChild;
    resultsEl.prepend(host);
  }
  corpusState.expanded.add(kernelKey(k.arch, kid));
  openKernelBody(k, Number.isFinite(addr) ? addr : null);
  revealKernelCard(host);
}

// Brings a kernel card to the top of the box that scrolls the results, and scrolls nothing around it: scrollIntoView
// also scrolled the page, which put the search bar out of sight, so a click on an example line left only its strip
// of heads at the top and no way to start a new search in view. Below 720 px the whole search
// page is that box (style.css).
function revealKernelCard(host) {
  if (!host) return;
  const results = host.closest('.search-results');
  const box = results && getComputedStyle(results).overflowY !== 'visible' ? results : host.closest('.search-page');
  if (!box) return;
  const top = host.getBoundingClientRect().top - box.getBoundingClientRect().top + box.scrollTop;
  box.scrollTo({ top, behavior: 'smooth' });
}

function focusKernelSassAddr(k, addr) {
  const body = kernelBodyEl(k);
  if (!body) return;
  const scroll = body.querySelector('.ks-viz-scroll');
  const st = scroll && scroll._viz;
  if (st) {
    st.clearClass('ks-focus');
    const insIdx = st.addrToItem.has(addr) ? st.items[st.addrToItem.get(addr)].i : null;
    if (insIdx != null) {
      st.scrollToAddr(addr, 'center');
      st.setRowClass(insIdx, 'ks-focus', true);
    }
  }
}

// The PTX and CUDA-source panes differ only in these fields, so helpers take a descriptor, not twins.
const PANE_KINDS = {
  ptx: {
    sel: '.ks-ptx-scroll', prop: '_ptx', focusCls: 'kp-focus',
    validRef: (line) => Number.isFinite(line),
    setRefClass: (st, line, cls, on) => st.setLineClass(line, cls, on),
    scrollToRef: (st, line) => st.scrollToLine(line, 'center'),
    sassIdxHits: sassIdxForPtxLine,
    refMap: (d) => d.linemap || {},
    refMatches: (v, line) => v === line,
    hitCls: 'ks-ptxhit', fsHitCls: 'ks-ptx-hot',
  },
  src: {
    sel: '.ks-src-scroll', prop: '_src', focusCls: 'kc-focus',
    validRef: (key) => !!key,
    setRefClass: (st, key, cls, on) => st.setKeyClass(key, cls, on),
    scrollToRef: (st, key) => st.scrollToKey(key, 'center'),
    sassIdxHits: sassIdxForSrcKey,
    refMap: (d) => d.srcmap || {},
    refMatches: (v, key) => srcKey(v[0], v[1]) === key,
    hitCls: 'ks-srchit', fsHitCls: 'ks-srchit',
  },
};

// Through the virtualized scroller, so it works when the row is not mounted.
function focusPaneRef(body, kind, ref, scroll = true) {
  const p = PANE_KINDS[kind];
  const el = body && body.querySelector(p.sel);
  const st = el && el[p.prop];
  if (!st || !p.validRef(ref)) return;
  st.clearClass(p.focusCls);
  p.setRefClass(st, ref, p.focusCls, true);
  if (scroll) p.scrollToRef(st, ref);
}

function scrollKernelPtxLine(k, line) { focusPaneRef(kernelBodyEl(k), 'ptx', line); }
function scrollKernelSrcLine(k, key) { focusPaneRef(kernelBodyEl(k), 'src', key); }

function highlightSassForPane(k, kind, ref) {
  const body = kernelBodyEl(k);
  const p = PANE_KINDS[kind];
  if (!body || !p.validRef(ref)) return;
  const scroll = body.querySelector('.ks-viz-scroll');
  const st = scroll && scroll._viz;
  const model = corpusState.analysisCache.get(kernelKey(k.arch, k.id));
  if (!st || !model) return;
  const hits = p.sassIdxHits(model, corpusState.kernelCache.get(kernelKey(k.arch, k.id)) || {}, ref);
  // A cold pane row does nothing rather than clear the reader's highlight.
  if (!hits.length) return;
  st.clearClass(p.hitCls);
  focusPaneRef(body, kind, ref, false);
  for (const idx of hits) st.setRowClass(idx, p.hitCls, true);
  st.scrollToInsn(hits[0], 'center');
}
function highlightSassForPtxLine(k, line) { highlightSassForPane(k, 'ptx', line); }
function highlightSassForSrcLine(k, key) { highlightSassForPane(k, 'src', key); }

// Capture + stopPropagation: a glass inside a clickable row must not also toggle it. Buttons need
// `sass-search-btn` + `data-sass`.
function bindGlobalSassSearch() {
  lifecycle.listen(document, 'click', (e) => {
    const btn = e.target.closest && e.target.closest('.sass-search-btn');
    if (!btn) return;
    e.preventDefault();
    e.stopPropagation();
    // A glass inside an expanded kernel remembers kernel + line so the search can jump back.
    let focus = null;
    const scroll = btn.closest('.ks-viz-scroll[data-kid]');
    const row = btn.closest('.ks-row[data-addr]');
    if (scroll && row) {
      const k = kernelOf(scroll);
      const addr = parseInt(row.dataset.addr, 10);
      if (k && Number.isFinite(addr)) focus = { kid: k.id, arch: k.arch, addr };
    }
    searchSameSass(btn.dataset.sass || '', focus ? { focus } : undefined);
  }, true);
}

const CORPUS_STALL_SELECTS = [['corpusStallAMin', 'stall_a_min'], ['corpusStallAMax', 'stall_a_max'],
  ['corpusStallBMin', 'stall_b_min'], ['corpusStallBMax', 'stall_b_max']];

function corpusStallValues() {
  return CORPUS_STALL_SELECTS.map(([id]) => {
    const v = document.getElementById(id)?.value || 'any';
    return /^(?:[0-9]|1[0-5])$/.test(v) ? v : 'any';
  });
}

function syncCorpusFilterSummary() {
  const value = id => document.getElementById(id)?.value?.trim() || '';
  // Dependency and stall bounds constrain A→B pairs: without B they are inert, so disable them (values kept).
  const hasB = !!value('corpusSearchB');
  for (const id of ['corpusDepFilter', ...CORPUS_STALL_SELECTS.map(([sid]) => sid)]) {
    const sel = document.getElementById(id);
    if (sel) sel.disabled = !hasB;
  }
  document.querySelectorAll('.search-dep-opt, .search-stall-opt').forEach(el => el.classList.toggle('search-opt-inert', !hasB));
  const inert = !hasB && (value('corpusDepFilter') !== 'either' || corpusStallValues().some(v => v !== 'any'));
  const filters = [value('corpusSearchB') && 'next instruction',
    value('corpusPtxFilter') !== 'either' && 'PTX',
    corpusState.hasSrcIndex && value('corpusSrcFilter') !== 'either' && 'source availability',
    value('corpusSearchB') && value('corpusDepFilter') !== 'either' && 'dependency',
    value('corpusSearchB') && corpusStallValues().some(v => v !== 'any') && 'stall cycles',
    corpusScopeArch() && value('corpusDirFilter') && 'source directory',
    corpusScopeArch() && value('corpusFileFilter') && 'filename'].filter(Boolean);
  const summary = document.getElementById('corpusFilterSummary');
  if (summary) {
    summary.textContent = (filters.length ? `Filters & display · ${filters.join(', ')}` : 'Filters & display')
      + (inert ? ' · dependency/stall bounds need a next instruction' : '');
  }
}

function initCorpusSearch() {
  if (corpusState.inited) return;
  corpusState.inited = true;
  const inp = document.getElementById('corpusSearch');
  const inpB = document.getElementById('corpusSearchB');
  const ptxSel = document.getElementById('corpusPtxFilter');
  const btn = document.getElementById('corpusSearchBtn');
  const nocase = document.getElementById('corpusNocase');
  const scopeSel = document.getElementById('corpusArchScope');
  // The global arch selector owns corpus scope; never show another SM's counts in flight.
  corpusState.arch = corpusScopeArch();
  updateCorpusScopeUI();
  loadCorpusMeta();
  if (scopeSel) {
    scopeSel.value = corpusState.scope;
    lifecycle.listen(scopeSel, 'change', () => {
      corpusState.scope = scopeSel.value === 'all' ? 'all' : 'selected';
      // The search on screen re-runs under the new scope. A name-only search (names are per SM) becomes
      // the landing under All SMs.
      const had = corpusState.query || corpusState.fileRe || corpusState.dirRe;
      resetCorpusForArch();
      if (had) runCorpusSearch(0);
      else corpusPersistHash();
    });
  }
  if (inp) {
    lifecycle.listen(inp, 'keydown', e => { if (e.key === 'Enter') { e.preventDefault(); runCorpusSearch(); } });
    const savedQ = lsGet('corpusSearch.q');
    if (savedQ && !inp.value) inp.value = savedQ;
  }
  if (btn) lifecycle.listen(btn, 'click', () => runCorpusSearch());
  // New search: an empty pattern and no name filter is the landing (runCorpusSearch), with the box ready to type.
  const fresh = document.getElementById('corpusNewSearch');
  if (fresh) lifecycle.listen(fresh, 'click', () => {
    for (const id of ['corpusSearch', 'corpusSearchB', 'corpusFileFilter', 'corpusDirFilter']) {
      const el = document.getElementById(id);
      if (el) el.value = '';
    }
    runCorpusSearch(0);
    inp?.focus();
  });
  // The server skips recovery under ctrl=0.
  const ctrlShow = document.getElementById('corpusCtrlShow');
  if (ctrlShow) {
    ctrlShow.checked = corpusState.showCtrl;
    lifecycle.listen(ctrlShow, 'change', () => {
      corpusState.showCtrl = ctrlShow.checked;
      lsSet('corpusSearch.showCtrl', ctrlShow.checked ? '1' : '0');
      if (corpusState.query || corpusState.fileRe || corpusState.dirRe) { runCorpusSearch(corpusState.offset); }
    });
  }
  const exCtx = document.getElementById('corpusExCtx');
  if (exCtx) {
    exCtx.checked = corpusState.exCtx;
    lifecycle.listen(exCtx, 'change', () => {
      corpusState.exCtx = exCtx.checked;
      lsSet('corpusSearch.exCtx', exCtx.checked ? '1' : '0');
      if (corpusState.query) runCorpusSearch(corpusState.offset);
    });
  }
  bindNameAutocomplete('corpusFileFilter', 'files');
  bindNameAutocomplete('corpusDirFilter', 'dirs');
  // A saved preference overrides the shipped checkbox.
  if (nocase) {
    const savedNc = lsGet('corpusSearch.nocase');
    if (savedNc != null) nocase.checked = savedNc === '1';
    corpusState.nocase = nocase.checked;
    lifecycle.listen(nocase, 'change', () => {
      corpusState.nocase = nocase.checked;
      lsSet('corpusSearch.nocase', nocase.checked ? '1' : '0');
      if (corpusState.query) runCorpusSearch();
    });
  }
  // B is not restored from storage: a pair search rides the hash (q2:), and a remembered B silently
  // turned every later search, a q: link's included, into a pair search.
  if (inpB) {
    lifecycle.listen(inpB, 'keydown', e => { if (e.key === 'Enter') { e.preventDefault(); runCorpusSearch(); } });
    lsRemove('corpusSearch.qB');
  }
  // Never assign corpusState.<key> here: runCorpusSearch diffs the live <select> against the old state to
  // decide whether to reset pagination.
  const srcSel = document.getElementById('corpusSrcFilter');
  const depSel = document.getElementById('corpusDepFilter');
  for (const [sel, key] of [[ptxSel, 'ptx'], [srcSel, 'src'], [depSel, 'dep']]) {
    if (!sel) continue;
    const saved = lsGet('corpusSearch.' + key);
    if (saved && ['either', 'with', 'without'].includes(saved)) sel.value = saved;
    lifecycle.listen(sel, 'change', () => {
      lsSet('corpusSearch.' + key, sel.value);
      if (corpusState.query) runCorpusSearch();
    });
  }
  for (const [id, key] of CORPUS_STALL_SELECTS) {
    const sel = document.getElementById(id);
    if (!sel) continue;
    sel.innerHTML = '<option value="any">any</option>' +
      Array.from({ length: 16 }, (_, n) => `<option value="${n}">${n}</option>`).join('');
    const saved = lsGet('corpusSearch.' + key);
    if (saved && /^(?:any|[0-9]|1[0-5])$/.test(saved)) sel.value = saved;
    lifecycle.listen(sel, 'change', () => {
      lsSet('corpusSearch.' + key, sel.value);
      if (corpusState.query) runCorpusSearch();
    });
  }
  const filters = document.getElementById('corpusFilters');
  lifecycle.listen(filters, 'input', syncCorpusFilterSummary);
  lifecycle.listen(filters, 'change', syncCorpusFilterSummary);
  const clearFilters = save => {
    for (const id of ['corpusSearchB', 'corpusDirFilter', 'corpusFileFilter']) document.getElementById(id).value = '';
    for (const [id, key] of [['corpusPtxFilter', 'ptx'], ['corpusSrcFilter', 'src'], ['corpusDepFilter', 'dep']]) {
      document.getElementById(id).value = 'either';
      if (save) lsSet('corpusSearch.' + key, 'either');
    }
    for (const [id, key] of CORPUS_STALL_SELECTS) {
      const sel = document.getElementById(id);
      if (sel) sel.value = 'any';
      if (save) lsSet('corpusSearch.' + key, 'any');
    }
    syncCorpusFilterSummary();
  };
  lifecycle.listen(document.getElementById('corpusClearFilters'), 'click', () => {
    clearFilters(true);
    runCorpusSearch(0);
  });
  syncCorpusFilterSummary();
  document.querySelectorAll('.search-eg').forEach(b => {
    lifecycle.listen(b, 'click', () => {
      if (inp) inp.value = b.dataset.q || '';
      runCorpusSearch();
    });
  });
  const results = document.getElementById('searchResults');
  if (results) {
    lifecycle.listen(results, 'click', e => {
      if (e.target.closest('.search-reset')) {
        document.getElementById('corpusClearFilters').click();
        inp?.focus();
        return;
      }
      if (e.target.closest('.sl-example')) {
        // Let the link drive navigation, including Back. The example needs
        // its own filters but must leave saved preferences alone.
        if (!e.button && !e.ctrlKey && !e.metaKey && !e.shiftKey && !e.altKey) clearFilters(false);
        return;
      }
      // Search glasses are handled by the global capture listener, which stops propagation first.
      if (handleFacetClick(e)) return;
      // A line's ◆ (its head in the atlas) and ↗ (its instruction page) do not open the kernel.
      const lineBtn = e.target.closest('.skr-ex-atlas, .skr-ex-instr');
      if (lineBtn && results.contains(lineBtn)) {
        e.stopPropagation();
        if (lineBtn.classList.contains('skr-ex-atlas')) openHeadInAtlas(lineBtn.dataset.head, lineBtn.dataset.arch, lineBtn);
        else openLineInstr(lineBtn);
        return;
      }
      if (handleJumpChipClick(e)) return;
      const ptxJump = e.target.closest('.ks-ptxline[data-ptxline]');
      if (ptxJump && results.contains(ptxJump)) {
        e.stopPropagation();
        scrollKernelPtxLine(kernelOf(ptxJump.closest('.search-kernel')), parseInt(ptxJump.dataset.ptxline, 10));
        return;
      }
      const ptxRow = e.target.closest('.kp-row[data-ptxline]');
      if (ptxRow && results.contains(ptxRow)) {
        highlightSassForPtxLine(kernelOf(ptxRow.closest('.search-kernel')), parseInt(ptxRow.dataset.ptxline, 10));
        return;
      }
      const srcJump = e.target.closest('.ks-srcline[data-srcline]');
      if (srcJump && results.contains(srcJump)) {
        e.stopPropagation();
        scrollKernelSrcLine(kernelOf(srcJump.closest('.search-kernel')), srcJump.dataset.srcline);
        return;
      }
      const srcRow = e.target.closest('.kc-row[data-srcline]');
      if (srcRow && results.contains(srcRow)) {
        highlightSassForSrcLine(kernelOf(srcRow.closest('.search-kernel')), srcRow.dataset.srcline);
        return;
      }
      // A click on a SASS instruction or register locks it. After the badge/chip handlers so those win.
      if (handlePaneToggleClick(e)) return;
      const fsHead = e.target.closest('.skr-fullscreen');
      if (fsHead) {
        e.stopPropagation();
        openSearchKernelFullscreen(parseInt(fsHead.dataset.kid, 10), fsHead,
                                   fsHead.dataset.arch || '');
        return;
      }
      const xrHead = e.target.closest('.skr-instr');
      if (xrHead) {
        e.stopPropagation();
        openSearchKernelInstr(parseInt(xrHead.dataset.kid, 10), xrHead,
                              xrHead.dataset.arch || '');
        return;
      }
      if (handleSassPinClick(e)) return;
      const head = e.target.closest('.skr-head');
      if (head && results.contains(head)) {
        const k = kernelOf(head);
        // focusMatch only matters on the open path.
        if (k) toggleKernel(k, !corpusState.expanded.has(kernelKey(k.arch, k.id)));
        return;
      }
      // A line with data-addr jumps to that instruction; others expand and scroll to the first match.
      if (!e.target.closest('.sass-search-btn')) {
        const exRow = e.target.closest('.skr-ex-wrap, .skr-pair-row');
        if (exRow && results.contains(exRow)) {
          const k = kernelOf(exRow.closest('.search-kernel'));
          const addr = parseInt(exRow.dataset.addr, 10);
          if (k) {
            if (Number.isFinite(addr)) openKernelInSearch(k.id, addr, k.arch);
            else if (!corpusState.expanded.has(kernelKey(k.arch, k.id))) toggleKernel(k, true);
          }
          return;
        }
      }
      const copyBtn = e.target.closest('[data-copy]');
      if (copyBtn) { copyWithFlash(copyBtn, copyBtn.dataset.copy || '', { ms: 900, label: false }); }
    });
    lifecycle.listen(results, 'change', e => {
      const t = e.target.closest('input[data-viz]');
      if (!t) return;
      const scroll = t.closest('.ks-col-sass')?.querySelector('.ks-viz-scroll');
      const k = scroll ? kernelOf(scroll) : null;
      if (k) {
        const d = corpusState.kernelCache.get(kernelKey(k.arch, k.id));
        onVizToggleChange(d || null, kernelBodyEl(k), t.dataset.viz, t.checked);
      } else {
        onVizToggleChange(null, null, t.dataset.viz, t.checked);
      }
    });
    lifecycle.listen(results, 'mouseover', e => { onKernelHover(e, true); onCorpusHover(e, true); });
    lifecycle.listen(results, 'mouseout', e => { onKernelHover(e, false); onCorpusHover(e, false); });
    lifecycle.listen(results, 'focusin', e => { if (e.target.closest?.('#searchFacets .sf-chip')) onCorpusHover(e, true); });
    lifecycle.listen(results, 'focusout', e => { if (e.target.closest?.('#searchFacets .sf-chip')) onCorpusHover(e, false); });
  }
  bindCorpusKeys();
  // Any navigation cancels a result action still waiting on the server, so its late answer never pulls the reader back.
  const cancelPending = () => { lifecycle.advance('searchInstr'); lifecycle.advance('corpusAtlas'); };
  lifecycle.listen(window, 'popstate', cancelPending);
  lifecycle.listen(window, 'hashchange', cancelPending);
  lifecycle.listen(document.getElementById('viewTabs'), 'click', cancelPending, true);
  if (results && !results.children.length) renderCorpusLanding('');
  const chips = document.getElementById('searchArchChips');
  if (chips) lifecycle.listen(chips, 'click', e => {
    const c = e.target.closest('.search-arch-chip');
    if (!c) return;
    const arch = c.dataset.arch;
    if (!arch) return;
    corpusState.scope = 'selected';
    updateCorpusScopeUI();
    if (arch === state.arch) {
      resetCorpusForArch();
      runCorpusSearch(0);
      return;
    }
    switchArch(arch).then(lifecycle.guard(() => runCorpusSearch())).catch(lifecycle.guard(err => {
      const status = document.getElementById('searchStatus');
      if (status) status.textContent = `architecture switch failed: ${err}`;
    }));
  });
}

// Fetched once per arch per session; matching is a case-insensitive substring, but the value goes to the server as a regex.
function corpusNamesFor(arch) {
  if (!arch) return Promise.resolve(null);
  const cached = corpusState.namesCache.get(arch);
  if (cached) return Promise.resolve(cached);
  return lifecycle.fetch('/api/corpus_names?arch=' + encodeURIComponent(arch)) .then(lifecycle.guard(r => r.json())) .then(lifecycle.guard(d => {
      if (!d || !d.ok) return null;
      corpusState.namesCache.set(arch, d);
      return d;
    })).catch(lifecycle.guard(() => null));
}

function bindNameAutocomplete(inputId, kind) {
  const inp = document.getElementById(inputId);
  const list = document.getElementById(inputId + 'List');
  if (!inp || !list) return;
  let options = null;
  let optArch = null;
  let sel = -1;
  const hide = () => { list.hidden = true; sel = -1; };
  const render = () => {
    // The fetch is async: never reopen the list for an input the reader has left.
    if (document.activeElement !== inp) { hide(); return; }
    const typed = inp.value.trim().toLowerCase();
    if (!options) { hide(); return; }
    // The source value is a regex when it compiles, else a substring.
    let dirTest = null;
    if (kind === 'files') {
      const src = (document.getElementById('corpusDirFilter')?.value || '').trim();
      if (src) {
        try {
          const re = new RegExp(src, 'i');
          dirTest = d => re.test(d || '');
        } catch (_) {
          const sub = src.toLowerCase();
          dirTest = d => (d || '').toLowerCase().includes(sub);
        }
      }
    }
    const hits = [];
    for (const opt of options) {
      const name = opt[0];
      if (dirTest && !dirTest(opt[2])) continue;
      if (!typed || name.toLowerCase().includes(typed)) {
        hits.push(opt);
        if (hits.length === 50) break;
      }
    }
    if (!hits.length) { hide(); return; }
    list.innerHTML = hits.map((opt, i) =>
      `<div class="name-ac-opt${i === sel ? ' name-ac-sel' : ''}" data-name="${escapeHtml(opt[0])}"` +
      `${opt[2] ? ` title="${escapeHtml(opt[2])}"` : ''}>` +
      `<span class="name-ac-name">${escapeHtml(opt[0] || '(no directory)')}</span>` +
      `<span class="name-ac-n">${opt[1]}</span></div>`).join('');
    list.hidden = false;
  };
  const refresh = () => {
    const arch = corpusScopeArch();
    if (!arch) { hide(); return; }
    if (optArch === arch && options) { render(); return; }
    corpusNamesFor(arch).then(lifecycle.guard(d => {
      if (!d) { hide(); return; }
      optArch = arch;
      options = d[kind] || [];
      render();
    }));
  };
  lifecycle.listen(inp, 'focus', refresh);
  lifecycle.listen(inp, 'input', () => { sel = -1; refresh(); });
  lifecycle.listen(inp, 'keydown', e => {
    if (e.key === 'Enter') {
      e.preventDefault();
      const rows = list.hidden ? [] : [...list.children];
      if (sel >= 0 && rows[sel]) {
        inp.value = '^' + escapeRegex(rows[sel].dataset.name) + '$';
      }
      hide();
      runCorpusSearch();
      return;
    }
    if (e.key === 'Escape') { hide(); return; }
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      const rows = list.hidden ? [] : [...list.children];
      if (!rows.length) return;
      e.preventDefault();
      sel = e.key === 'ArrowDown' ? (sel + 1) % rows.length : (sel - 1 + rows.length) % rows.length;
      rows.forEach((r, i) => r.classList.toggle('name-ac-sel', i === sel));
      rows[sel].scrollIntoView({ block: 'nearest' });
    }
  });
  lifecycle.listen(list, 'mousedown', e => {
    const opt = e.target.closest('.name-ac-opt');
    if (!opt) return;
    e.preventDefault();
    inp.value = '^' + escapeRegex(opt.dataset.name) + '$';
    hide();
    runCorpusSearch();
  });
  lifecycle.listen(inp, 'blur', () => lifecycle.timeout(hide, 150));
}

function escapeRegex(s) { return String(s).replace(/[.*+?^${}()|[\]\\]/g, '\\$&'); }

// Exactly one printed head: never a longer head (HMMA.16816.F32 must not find HMMA.16816.F32.BF16) nor
// another mnemonic ending in it (LDC in ULDC). `(^| )`, not `\b`: the index's prefilter keeps it fast.
function exactHeadPattern(head) {
  return '(^| )' + escapeRegex(String(head || '')) + '( |$)';
}
function mnemonicPattern(op) {
  return '(^| )' + escapeRegex(String(op || '')) + '(\\.| |$)';
}
function exactHeadOfQuery(q) {
  const m = /^\(\^\| \)((?:[^\\()|\s]|\\.)+)\( \|\$\)$/.exec(String(q || ''));
  return m ? m[1].replace(/\\(.)/g, '$1') : null;
}
function mnemonicOfQuery(q) {
  const m = /^\(\^\| \)([A-Za-z][A-Za-z0-9_]*)\(\\\.\| \|\$\)$/.exec(String(q || ''));
  return m ? m[1] : null;
}
// Null when the query starts with anything else (`.*MMA`, `\w+`, `[HI]MMA`).
function queryLeadMnemonic(q) {
  let s = String(q || '').trim();
  s = s.replace(/^(?:\^|\(\^\|(?: |\\s)\)|\\b)/, '');
  s = s.replace(/^@!?U?P[T0-9]\s+/i, '');
  const m = /^([A-Za-z][A-Za-z0-9_]*)/.exec(s);
  return m ? m[1].toUpperCase() : null;
}
// For emphasis and facets only: the server runs Rust's regex. The u flag refuses escapes JavaScript would
// read as literals where Rust means something else (\A, \z, \pL), so such a pattern goes unmarked.
function compileSearchRegex(q, nocase) {
  if (!q) return null;
  try { return new RegExp(q, nocase ? 'iu' : 'u'); } catch (_) { return null; }
}
// Merged [start, end) ranges, empty matches skipped.
function searchMatchRanges(text, re) {
  const out = [];
  const s = String(text || '');
  if (!re || !s) return out;
  const g = new RegExp(re.source, re.flags.replace('g', '') + 'g');
  let m, n = 0;
  while ((m = g.exec(s)) !== null && n++ < 200) {
    if (!m[0].length) { g.lastIndex++; continue; }
    const a = m.index, b = a + m[0].length;
    const last = out[out.length - 1];
    if (last && a <= last[1]) last[1] = Math.max(last[1], b);
    else out.push([a, b]);
  }
  return out;
}
function markedSlice(text, ranges, from, to) {
  const s = String(text || '');
  let html = '', pos = from;
  for (const [a0, b0] of ranges || []) {
    const a = Math.max(a0, from), b = Math.min(b0, to);
    if (b <= a) continue;
    if (a > pos) html += escapeHtml(s.slice(pos, a));
    html += '<mark>' + escapeHtml(s.slice(a, b)) + '</mark>';
    pos = b;
  }
  if (pos < to) html += escapeHtml(s.slice(pos, to));
  return html;
}
// [start, end) spans: the guard predicate (or null), the head and the operands; `mn` is the mnemonic alone.
function splitSassLine(text) {
  const s = String(text || '');
  let i = 0;
  const skip = () => { while (i < s.length && /\s/.test(s[i])) i++; };
  const word = () => { const a = i; while (i < s.length && !/\s/.test(s[i])) i++; return [a, i]; };
  skip();
  let pred = null;
  if (s[i] === '@') { pred = word(); skip(); }
  const head = word();
  skip();
  const end = s.replace(/\s+$/, '').length;
  const headText = s.slice(head[0], head[1]);
  return { pred, head, ops: [Math.min(i, end), end], headText, mn: headText.split('.')[0] };
}
// The path before the file, less a trailing SM directory (server _dir_display).
function cubinSource(cubin) {
  const s = String(cubin || '');
  const i = s.lastIndexOf('/');
  return i < 0 ? '' : s.slice(0, i).replace(/(^|\/)sm_\d+[a-z]{0,2}$/i, '');
}
// Drops the return type and arguments, then template arguments, then namespaces while too long:
// `void ns::gemm<…>(…)` → `gemm<…>`.
function fnShort(name, max) {
  const cap = max || 48;
  const s = String(name || '').trim().replace(/\(anonymous namespace\)/g, '{anon}');
  if (!s) return '';
  let depth = 0, start = 0, end = s.length;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === '<') depth++;
    else if (ch === '>') depth = Math.max(0, depth - 1);
    else if (depth === 0 && ch === '(') { end = i; break; }
    else if (depth === 0 && ch === ' ') start = i + 1;
  }
  let out = s.slice(start, end).trim() || s;
  if (out.length <= cap) return out;
  let t = '';
  depth = 0;
  for (const ch of out) {
    if (ch === '<') { if (!depth) t += '<…>'; depth++; }
    else if (ch === '>') depth = Math.max(0, depth - 1);
    else if (!depth) t += ch;
  }
  out = t;
  if (out.length <= cap) return out;
  const parts = out.split('::');
  if (parts.length > 1) out = '…::' + parts[parts.length - 1];
  return out.length <= cap ? out : out.slice(0, cap - 1) + '…';
}
// The values the head prints, plus an unprinted axis only while another combination those pins keep has
// more rows (atlas.js derive). null: not seen.
function atlasPinsForHead(doc, head) {
  const combos = (doc && doc.combos) || [];
  const target = combos.find(c => c.head === head);
  if (!target) return null;
  const vals = target.vals || [];
  const pins = new Map();
  vals.forEach((t, j) => { if (t) pins.set(j, t); });
  const top = () => {
    let best = null;
    for (const c of combos) {
      let ok = true;
      for (const [j, t] of pins) if ((c.vals || [])[j] !== t) { ok = false; break; }
      if (ok && (!best || (c.rows || 0) > (best.rows || 0))) best = c;
    }
    return best;
  };
  for (let j = 0; j < vals.length && top() !== target; j++) if (!vals[j]) pins.set(j, '');
  return [...pins].sort((a, b) => a[0] - b[0]).map(([j, t]) => `x${j}=${t}`);
}
// view:browse, since an op link from another view opens the drawer's Encoding lab instead.
function buildAtlasHash(op, pins, arch) {
  const parts = [];
  const a = arch || state.arch;
  if (a) parts.push('arch:' + encodeURIComponent(a));
  parts.push(encodeURIComponent(op));
  if (pins && pins.length) parts.push('m:' + pins.map(encodeURIComponent).join(','));
  parts.push('view:browse');
  return '#' + parts.join('/');
}
// q: pattern, q2: next-instruction pattern, qd:/qf: directory and file filters, scope:all. applyHash
// percent-decodes before splitting on '/', so '/' and '%' are encoded twice and every pattern, a literal
// "%2F" included, comes back as written.
function searchHashPart(q, key) {
  return (key || 'q') + ':' + encodeURIComponent(String(q)).replace(/%(25|2F)/gi, '%25$1');
}
function searchQueryFromHash(v) {
  return String(v || '').replace(/%(25|2F)/gi, (_, h) => (h === '25' ? '%' : '/'));
}
function buildSearchHash(q, arch) {
  const parts = [];
  const a = arch || state.arch;
  if (a) parts.push('arch:' + encodeURIComponent(a));
  parts.push('view:search');
  if (q) parts.push(searchHashPart(q));
  return '#' + parts.join('/');
}
// Every new pattern is a Back-point, except the entry "search same SASS" just pushed for its own search
// (fillHashEntry). Never while a hash is being applied.
function corpusPersistHash() {
  if (state.view !== 'search' || _applyingNavHash) return;
  const fill = corpusState.fillHashEntry;
  corpusState.fillHashEntry = false;
  const h = currentNavHash();
  if (h === location.hash) return;
  // Paging is not a Back-point.
  const page = x => x.replace(/\/qo:\d+/, '');
  if (fill || page(h) === page(location.hash)) history.replaceState(null, '', h);
  else history.pushState(null, '', h);
}
// What the last search ran with, not what the boxes hold now.
function corpusSearchHashParts() {
  const out = [];
  if (corpusState.query) out.push(searchHashPart(corpusState.query, 'q'));
  if (corpusState.query && corpusState.queryB) out.push(searchHashPart(corpusState.queryB, 'q2'));
  if (corpusState.dirRe) out.push(searchHashPart(corpusState.dirRe, 'qd'));
  if (corpusState.fileRe) out.push(searchHashPart(corpusState.fileRe, 'qf'));
  if (corpusState.scope === 'all') out.push('scope:all');
  if (corpusState.offset > 0 && (corpusState.query || corpusState.dirRe || corpusState.fileRe))
    out.push('qo:' + corpusState.offset);
  return out;
}
// The search a hash names, into the boxes and run unless it already shows. What the hash leaves out is
// empty, so a q:-only link is a plain search of the selected SM; no q: and no name filter is the landing.
function applySearchHashQuery(s) {
  const inp = document.getElementById('corpusSearch');
  if (!inp) return;
  const want = { q: s.q || '', q2: s.q2 || '', dir: s.dir || '', file: s.file || '',
                 scope: s.all ? 'all' : 'selected', offset: s.offset > 0 ? s.offset : 0 };
  const shown = { q: corpusState.query, q2: corpusState.query ? corpusState.queryB : '',
                  dir: corpusState.dirRe, file: corpusState.fileRe, scope: corpusState.scope,
                  offset: corpusState.offset };
  const empty = !want.q && !want.dir && !want.file;
  if (empty && !shown.q && !shown.dir && !shown.file && want.scope === shown.scope) return;
  // Already shown: a pattern typed since (not run) stays in the box.
  if (!empty && corpusState.lastResp && Object.keys(want).every(k => want[k] === shown[k])) return;
  inp.value = want.q;
  const set = (id, v) => { const el = document.getElementById(id); if (el) el.value = v; };
  set('corpusSearchB', want.q2);
  set('corpusDirFilter', want.dir);
  set('corpusFileFilter', want.file);
  if (want.scope !== corpusState.scope) {
    corpusState.scope = want.scope;
    resetCorpusForArch();
  }
  runCorpusSearch(want.offset);
}
// Heads: one mnemonic's seen combinations the query matches, with their share of its corpus rows.
function headFacetRows(doc, re) {
  const combos = (doc && doc.combos) || [];
  const total = combos.reduce((n, c) => n + (c.rows || 0), 0) || 1;
  return combos.filter(c => { re.lastIndex = 0; return re.test(c.head); })
    .map(c => ({ val: c.head, rows: c.rows || 0, share: (c.rows || 0) / total }))
    .sort((a, b) => (b.rows - a.rows) || (a.val < b.val ? -1 : a.val > b.val ? 1 : 0));
}
// Every mnemonic the query can match (name, most printed heads, or name.token), and the one it starts
// with; shares are of these mnemonics' rows together.
function opsFacetRows(ix, re, lead) {
  const out = [];
  for (const o of (ix && ix.ops) || []) {
    const m = o.mnemonic;
    const cands = [m, ...(o.top || []).map(t => (t && t[0] ? m + '.' + t[0] : m)),
      ...(o.tokens || []).map(t => m + '.' + t)];
    if (m === lead || (re && cands.some(c => { re.lastIndex = 0; return re.test(c); })))
      out.push({ val: m, rows: o.rows || 0 });
  }
  const total = out.reduce((n, r) => n + r.rows, 0) || 1;
  out.forEach(r => { r.share = r.rows / total; });
  return out.sort((a, b) => (b.rows - a.rows) || (a.val < b.val ? -1 : a.val > b.val ? 1 : 0));
}
function sourceFacetRows(results) {
  const by = new Map();
  for (const r of results || []) {
    const src = cubinSource(r.cubin || '');
    const e = by.get(src) || { val: src, kernels: 0, matches: 0 };
    e.kernels++;
    e.matches += r.matches || 0;
    by.set(src, e);
  }
  return [...by.values()].sort((a, b) => (b.kernels - a.kernels) || (b.matches - a.matches)
    || (a.val < b.val ? -1 : a.val > b.val ? 1 : 0));
}
function ctrlCellTip(c) {
  if (!c) return 'No control word: this instruction\'s 128 bits were not recovered.';
  const lines = [`stall ${c.stall}: the warp waits ${c.stall} cycle${c.stall === 1 ? '' : 's'} before its next instruction issues`];
  if (!c.keepIssuing) lines.push('yield: the warp may give way to another warp after this instruction');
  if (c.writeBar != null) lines.push(`↑${c.writeBar} sets write scoreboard ${c.writeBar}: released when its result is written`);
  if (c.readBar != null) lines.push(`↓${c.readBar} sets read scoreboard ${c.readBar}: released once its sources are read`);
  lines.push(c.waitSet.length
    ? `● waits on scoreboard${c.waitSet.length > 1 ? 's' : ''} ${c.waitSet.join(', ')} before it issues`
    : 'waits on no scoreboard');
  return lines.join('\n');
}
// The stall over a meter, a yield mark, the scoreboards it sets (↑ write, ↓ read), six dots for waits.
function ctrlCellHtml(c) {
  if (!c) return `<span class="skr-cw skr-cw-none" title="${escapeHtml(ctrlCellTip(null))}"></span>`;
  const sb = (c.writeBar != null ? `<b class="w">↑${c.writeBar}</b>` : '')
    + (c.readBar != null ? `<b class="r">↓${c.readBar}</b>` : '');
  const dots = c.waitSet.length
    ? [0, 1, 2, 3, 4, 5].map(n => `<i${c.waitSet.includes(n) ? ' class="on"' : ''}></i>`).join('') : '';
  return `<span class="skr-cw${c.stall >= 6 ? ' skr-cw-hi' : ''}" title="${escapeHtml(ctrlCellTip(c))}">`
    + `<span class="skr-cw-st" style="--st:${c.stall}">${c.stall}</span>`
    + `<span class="skr-cw-y">${c.keepIssuing ? '' : 'y'}</span>`
    + `<span class="skr-cw-sb">${sb}</span><span class="skr-cw-wt">${dots}</span></span>`;
}

export { CORPUS_STALL_SELECTS, PANE_KINDS, applySearchHashQuery, atlasPinsForHead, bindGlobalSassSearch, searchLeadText,
  buildAtlasHash, buildSearchHash, compileSearchRegex, corpusPersistHash, corpusScopeArch,
  corpusSearchHashParts, corpusStallValues, corpusState, ctrlCellHtml, cubinSource, escapeRegex,
  exactHeadOfQuery, exactHeadPattern, fnShort, focusKernelSassAddr, focusPaneRef, headFacetRows,
  initCorpusSearch, kernelBodyEl, kernelBodyId, kernelCardEl, kernelKey, kernelOf, markedSlice,
  mnemonicOfQuery, mnemonicPattern, openKernelInSearch, opsFacetRows, queryLeadMnemonic, resetCorpusForArch,
  saveVizPrefs, searchHashPart, searchMatchRanges, searchQueryFromHash, searchSameSass, sourceFacetRows,
  splitSassLine, stripSassDecoration, syncCorpusFilterSummary };
