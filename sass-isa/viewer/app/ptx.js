// PTX and SASS: the cross-reference, probe examples, presence, timing-law glue, the full-screen visualizer.
import { hashParts as timingHashParts, showTimingLaw } from '../timing_law.js?v=timing_law_v1';
import { mountPtxMap } from '../ptxmap.js?v=ptxmap_v3';
import { archCapability, escapeHtml, isPlaceholderToken, lifecycle, state } from './core.js';
import { buildAtlasHeadHash, buildAtlasOpHash, buildAtlasPtxHash, buildPtxHash, copyWithFlash, ensurePtxExamples,
  followNavHash, ptxAtlasBridge, ptxAtlasDoc, ptxAtlasRoute, ptxExamplesReady, pushNav, replaceNav } from './nav.js';
import { hoverLatch, swapPaint } from './cutile.js';
import { displayArch, shortArch } from './arch.js';
import { bitSampleKey } from './detail.js';
import { PANE_KINDS, corpusState, focusPaneRef, kernelBodyEl, kernelKey, kernelOf, saveVizPrefs } from './corpus.js';
import { demangleShort, runCorpusSearch } from './results.js';
import { handleJumpChipClick, handlePaneToggleClick, handleSassPinClick, mountKernelBody, onKernelHover } from './kernel.js';
import { sassHead } from './sass_tokens.js';

// Full-screen SASS visualizer: the same kernel body, a new shell. `d` is shared by reference with its
// origin, so a schedule computed here shows there too.
const vizFsState = {
  open: false, d: null, origin: null, inited: false,
  histPushed: false,
  findMatches: null, findCursor: -1, findQuery: '',
};

function initVizFullscreen() {
  if (vizFsState.inited) return;
  vizFsState.inited = true;
  const body = document.getElementById('vizFsBody');
  const exit = document.getElementById('vizFsExit');
  // Wrapped so the click Event is not passed as `cause`.
  if (exit) lifecycle.listen(exit, 'click', () => exitVizFullscreen());
  lifecycle.listen(document, 'keydown', (e) => { if (e.key === 'Escape' && vizFsState.open) { exitVizFullscreen(); } });
  if (!body) return;
  lifecycle.listen(body, 'click', (e) => {
    if (handlePaneToggleClick(e)) return;
    if (handleJumpChipClick(e)) return;
    const ptxJump = e.target.closest('.ks-ptxline[data-ptxline]');
    if (ptxJump) {
      e.stopPropagation();
      vizFsScrollPtxLine(parseInt(ptxJump.dataset.ptxline, 10));
      return;
    }
    const ptxRow = e.target.closest('.kp-row[data-ptxline]');
    if (ptxRow) { vizFsHighlightPtx(parseInt(ptxRow.dataset.ptxline, 10)); return; }
    const srcJump = e.target.closest('.ks-srcline[data-srcline]');
    if (srcJump) { e.stopPropagation(); vizFsScrollSrcLine(srcJump.dataset.srcline); return; }
    const srcRow = e.target.closest('.kc-row[data-srcline]');
    if (srcRow) { vizFsHighlightSrc(srcRow.dataset.srcline); return; }
    if (handleSassPinClick(e)) return;
    const copyBtn = e.target.closest('[data-copy]');
    if (copyBtn) { copyWithFlash(copyBtn, copyBtn.dataset.copy || '', { ms: 900, label: false }); }
  });
  lifecycle.listen(body, 'change', (e) => {
    const t = e.target.closest('input[data-viz]');
    if (!t || !vizFsState.d) return;
    onVizToggleChange(vizFsState.d, body, t.dataset.viz, t.checked);
  });
  lifecycle.listen(body, 'mouseover', (e) => onKernelHover(e, true));
  lifecycle.listen(body, 'mouseout', (e) => onKernelHover(e, false));
  const findInput = document.getElementById('vizFsFindInput');
  if (findInput) {
    lifecycle.listen(findInput, 'input', () => vizFsFind(0, false));
    lifecycle.listen(findInput, 'keydown', (e) => {
      if (e.key === 'Enter') { e.preventDefault(); vizFsFind(e.shiftKey ? -1 : 1, true); }
      else if (e.key === 'Escape') { e.stopPropagation(); findInput.value = ''; vizFsFind(0, false); findInput.blur(); }
    });
  }
}

// step 0 recomputes matches and jumps to the first; +1/-1 advance, wrapping.
function vizFsFind(step, flash) {
  const input = document.getElementById('vizFsFindInput');
  const countEl = document.getElementById('vizFsFindCount');
  const body = document.getElementById('vizFsBody');
  const d = vizFsState.d;
  if (!input || !d) return;
  const scroll = body && body.querySelector('.ks-viz-scroll');
  const st = scroll && scroll._viz;
  if (!st) return;
  const q = input.value.trim().toLowerCase();
  if (!q) {
    vizFsState.findMatches = null;
    vizFsState.findCursor = -1;
    st.clearClass('ks-find-hit');
    if (countEl) countEl.textContent = '';
    return;
  }
  if (step === 0 || vizFsState.findQuery !== q || !vizFsState.findMatches) {
    const model = corpusState.analysisCache.get(kernelKey(d.arch, d.id));
    const insns = (model && model.insns) || [];
    const matches = [];
    for (const ins of insns) { if (ins.text && ins.text.toLowerCase().includes(q)) matches.push(ins.idx); }
    vizFsState.findMatches = matches;
    vizFsState.findQuery = q;
    vizFsState.findCursor = matches.length ? 0 : -1;
    st.clearClass('ks-find-hit');
    for (const idx of matches) st.setRowClass(idx, 'ks-find-hit', true);
  } else if (vizFsState.findMatches.length) {
    const n = vizFsState.findMatches.length;
    vizFsState.findCursor = ((vizFsState.findCursor + step) % n + n) % n;
  }
  const matches = vizFsState.findMatches;
  if (countEl) { countEl.textContent = matches.length ? `${vizFsState.findCursor + 1}/${matches.length}` : 'no match'; }
  if (!matches.length) return;
  const target = matches[vizFsState.findCursor];
  if (flash) st.flashInsn(target);
  else st.scrollToInsn(target, 'center');
}

// Full-screen twins of the pane helpers: raw line/src maps, no analysis model.
function vizFsHighlightPane(kind, ref) {
  const body = document.getElementById('vizFsBody');
  if (!body || !vizFsState.d) return;
  const scroll = body.querySelector('.ks-viz-scroll');
  const st = scroll && scroll._viz;
  if (!st) return;
  const p = PANE_KINDS[kind];
  st.clearClass(p.fsHitCls);
  focusPaneRef(body, kind, ref, false);
  let first = null;
  for (const [addrStr, v] of Object.entries(p.refMap(vizFsState.d))) {
    if (!p.refMatches(v, ref)) continue;
    const addr = parseInt(addrStr, 10);
    const slot = st.addrToItem.get(addr);
    if (slot == null) continue;
    st.setRowClass(st.items[slot].i, p.fsHitCls, true);
    if (first == null) first = addr;
  }
  if (first != null) st.scrollToAddr(first, 'center');
}
function vizFsScrollPtxLine(line) { focusPaneRef(document.getElementById('vizFsBody'), 'ptx', line); }
function vizFsScrollSrcLine(key) { focusPaneRef(document.getElementById('vizFsBody'), 'src', key); }
function vizFsHighlightPtx(line) { vizFsHighlightPane('ptx', line); }
function vizFsHighlightSrc(key) { vizFsHighlightPane('src', key); }

// The #vizFsBody host id lets findKernelContext target this body. focusAddr is flashed once mounted.
function enterVizFullscreen(d, origin, focusAddr) {
  if (!d) return;
  initVizFullscreen();
  const shell = document.getElementById('vizFullscreen');
  const bodyHost = document.getElementById('vizFsBody');
  const titleEl = document.getElementById('vizFsTitle');
  const metaEl = document.getElementById('vizFsMeta');
  if (!shell || !bodyHost) return;
  vizFsState.open = true;
  vizFsState.d = d;
  vizFsState.origin = origin || 'corpus';
  vizFsState.findMatches = null; vizFsState.findCursor = -1; vizFsState.findQuery = '';
  const findInput = document.getElementById('vizFsFindInput');
  const findCount = document.getElementById('vizFsFindCount');
  if (findInput) findInput.value = '';
  if (findCount) findCount.textContent = '';
  if (titleEl) {
    titleEl.textContent = demangleShort(d.function || String(d.id));
    titleEl.title = d.function || '';
  }
  if (metaEl) {
    const bits = [];
    if (d.arch) bits.push(displayArch(d.arch));
    bits.push(`${(d.n_sass || (d.sass || []).length).toLocaleString()} insns`);
    if (d.ic_present != null) bits.push(`${Number(d.ic_present).toLocaleString()} with bytes`);
    if (d.has_ptx || d.ptx) bits.push('PTX');
    metaEl.textContent = bits.join(' · ');
  }
  shell.hidden = false;
  document.body.classList.add('viz-fs-active');
  // A history sentinel, so Back closes full-screen first.
  if (!vizFsState.histPushed) {
    history.pushState({ fs: true }, '');
    vizFsState.histPushed = true;
  }
  // After the shell is visible, so the scroller measures the real height.
  mountKernelBody(bodyHost, d);
  if (Number.isFinite(focusAddr)) {
    const scroll = bodyHost.querySelector('.ks-viz-scroll');
    const st = scroll && scroll._viz;
    if (st && st.addrToItem.has(focusAddr)) {
      st.scrollToAddr(focusAddr, 'center');
      const slot = st.addrToItem.get(focusAddr);
      st.setRowClass(st.items[slot].i, 'ks-focus', true);
    }
  }
  document.getElementById('vizFsExit')?.focus();
}

// `cause` balances the history sentinel: 'button' pops it; 'popstate' the browser already did; after
// 'hashchange' it is stale, and history.back() would re-enter popstate.
function exitVizFullscreen(cause) {
  const shell = document.getElementById('vizFullscreen');
  const bodyHost = document.getElementById('vizFsBody');
  if (!shell) return;
  const d = vizFsState.d;
  shell.hidden = true;
  document.body.classList.remove('viz-fs-active');
  if (bodyHost) bodyHost.innerHTML = '';
  vizFsState.open = false;
  vizFsState.d = null;
  vizFsState.origin = null;
  if (vizFsState.histPushed) {
    vizFsState.histPushed = false;
    if (cause !== 'popstate' && cause !== 'hashchange') history.back();
  }
  // `d` is shared with the corpus row, whose badges may have changed: re-mount it if still on screen.
  if (!d) return;
  const body = kernelBodyEl({ id: d.id, arch: d.arch || '' });
  if (body && corpusState.expanded.has(kernelKey(d.arch, d.id))) mountKernelBody(body, d);
}

function findKernelContext(el) {
  const fsBody = el.closest('#vizFsBody');
  if (fsBody && vizFsState.d) return { d: vizFsState.d, body: fsBody };
  const k = kernelOf(el.closest('.search-kernel'));
  if (k) {
    const d = corpusState.kernelCache.get(kernelKey(k.arch, k.id));
    const body = kernelBodyEl(k);
    if (d && body) return { d, body };
  }
  return null;
}

function onVizToggleChange(d, body, key, checked) {
  corpusState.viz[key] = checked;
  saveVizPrefs();
  if (d && body) mountKernelBody(body, d);
}

function renderSearchPager(d) {
  const pagerEl = document.getElementById('searchPager');
  if (!pagerEl) return;
  const total = d.total_kernels;
  if (total <= d.limit) { pagerEl.innerHTML = ''; return; }
  const start = d.offset + 1;
  const end = Math.min(d.offset + d.shown, total);
  const prevOff = Math.max(0, d.offset - d.limit);
  const nextOff = d.offset + d.limit;
  const hasPrev = d.offset > 0;
  const hasNext = nextOff < total;
  pagerEl.innerHTML =
    `<button class="search-page-btn" ${hasPrev ? '' : 'disabled'} data-off="${prevOff}">‹ prev</button>` +
    `<span class="search-page-info">${start.toLocaleString()}–${end.toLocaleString()} of ${total.toLocaleString()} kernels</span>` +
    `<button class="search-page-btn" ${hasNext ? '' : 'disabled'} data-off="${nextOff}">next ›</button>`;
  pagerEl.querySelectorAll('.search-page-btn').forEach(b => {
    if (b.disabled) return;
    lifecycle.listen(b, 'click', () => {
      corpusState.expanded.clear();
      runCorpusSearch(parseInt(b.dataset.off, 10));
      document.getElementById('view-search')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  });
}

// Hover-panel payloads for the compact probe rows, rebuilt per render.
const _probeHoverData = new Map();
// Per-SM presence filter: 'new' = on the browsed SM but not on its last major-generation base; 'uniq' =
// only on the browsed SM. Heads without probe records are hidden with a count.
function archGenNum(arch) {
  const m = String(arch).match(/(\d+)/);
  return m ? parseInt(m[1], 10) : -1;
}
// Mirrors arch_diff.html's newGenBase. <=75 has none.
function newGenBaseNum(arch) {
  const n = archGenNum(arch);
  if (n >= 103) return 100;
  if (n >= 100) return 90;
  if (n >= 81) return 80;
  if (n >= 76) return 75;
  return null;
}
// sm_100 and sm_100a are one SM; sm_121a stays distinct from sm_120a.
function sameSmName(a, b) { return String(a).replace(/a$/, '') === String(b).replace(/a$/, ''); }
// null when the set is empty: a head with no per-SM evidence is unjudgeable, never silently passed.
function ptxPresencePass(mode, archSet, browsed, baseNum) {
  if (!archSet || !archSet.size) return null;
  const list = [...archSet];
  const hasBrowsed = list.some(a => sameSmName(a, browsed));
  if (mode === 'uniq') return hasBrowsed && list.every(a => sameSmName(a, browsed));
  if (mode === 'new')
    return hasBrowsed && baseNum != null && !list.some(a => archGenNum(a) === baseNum);
  return true;
}
// The cross-SM presence index unioned with the local per-record arch lists.
function ptxHeadArchSet(head, side, probe, presence) {
  const out = new Set();
  const idxList = presence && presence[side] ? presence[side][head] : null;
  if (Array.isArray(idxList)) {
    for (const i of idxList) {
      const a = presence.archs && presence.archs[i];
      if (a) out.add(String(a));
    }
  }
  if (Array.isArray(probe)) { for (const r of probe) for (const a of ((r && r.archs) || [])) out.add(String(a)); }
  return out;
}
// Empty means both filter options render disabled.
function ptxOracleArchs(corr, presence) {
  const out = new Set(
    presence && Array.isArray(presence.covered_archs) ? presence.covered_archs : []);
  for (const a of Object.keys(corr?.oracle?.meta?.archs || {})) out.add(a);
  if (out.size) return [...out];
  for (const side of ['ptx_to_sass', 'sass_to_ptx']) {
    for (const recs of Object.values(corr?.oracle?.[side] || {})) {
      if (!Array.isArray(recs)) continue;
      for (const r of recs) for (const a of ((r && r.archs) || [])) out.add(String(a));
    }
  }
  return [...out];
}
// undefined while never fetched, null when unavailable (then only local per-record archs judge).
function ensurePtxPresence() {
  if (state.ptxPresence !== undefined || state.ptxPresenceLoading) return;
  state.ptxPresenceLoading = true;
  lifecycle.fetch('/api/ptx_presence').then(lifecycle.guard(r => r.json())).then(lifecycle.guard(d => {
    state.ptxPresence = d && d.ok && d.available ? d : null;
  })).catch(lifecycle.guard(() => { state.ptxPresence = null; })).finally(lifecycle.guard(() => {
      state.ptxPresenceLoading = false;
      if (state.view === 'ptx') renderPtxCrossRef();
    }));
}
// One the probe set cannot judge is disabled. A settled artifact never rests on a disabled choice.
function ptxPresenceOptions(corr, presence) {
  const oracleArchs = (corr || presence) ? ptxOracleArchs(corr, presence) : [];
  const browsed = state.arch || '';
  const baseNum = newGenBaseNum(browsed);
  const baseArch = baseNum != null ? oracleArchs.find(a => archGenNum(a) === baseNum) : null;
  // Both fail closed on a thin universe: 'new' needs the base generation probed, 'uniq' at least one other
  // SM (a single-SM universe makes every head unique), and both need the browsed SM.
  const inUniverse = oracleArchs.some(a => sameSmName(a, browsed));
  const hasOther = oracleArchs.some(a => !sameSmName(a, browsed));
  const options = [
    { value: 'all', label: 'all' },
    { value: 'new', label: `new on ${shortArch(browsed)}` + (baseArch ? ` (vs ${shortArch(baseArch)})` : ''), disabled: !inUniverse || !baseArch },
    { value: 'uniq', label: `unique to ${shortArch(browsed)}`, disabled: !inUniverse || !hasOther },
  ];
  if (corr && options.some(o => o.value === state.ptxArchFilter && o.disabled)) state.ptxArchFilter = 'all';
  return { options, value: state.ptxArchFilter || 'all' };
}

// The hover card reads data-probe-ex: one id per record of the artifact on screen.
const _probeIds = new WeakMap();
let _probeIdsFor = null;
function ptxProbeId(r) {
  if (_probeIdsFor !== state.ptxCorr) { _probeHoverData.clear(); _probeIdsFor = state.ptxCorr; }
  let id = _probeIds.get(r);
  if (!id || !_probeHoverData.has(id)) {
    id = `p${_probeHoverData.size}`;
    const seq = Array.isArray(r && r.seq) ? r.seq.filter(x => Array.isArray(x) && typeof x[0] === 'string' && x[0]) : [];
    _probeHoverData.set(id, { r, seq });
    _probeIds.set(r, id);
  }
  return id;
}

// A record that names an entry only as a line of its sequence speaks for the one SM that printed it.
function ptxEntryArchs(e) {
  return ptxHeadArchSet(e.key, e.side, ptxEntryRecArchs(e), state.ptxPresence || null);
}
function ptxEntryRecArchs(e) {
  const only = e.seqOnly;
  if (!only || !only.size) return e.recs;
  return e.recs.map(r => (only.has(r) ? { archs: r && r.seq_arch ? [r.seq_arch] : [] } : r));
}
// The cross-SM index lists everything a probe prints on each SM, so what it lacks is corpus-only, counted
// in pooled lines that cannot tell the SMs apart. With no index, the local records are all there is.
function ptxIndexed(e, presence) {
  if (!presence) return true;
  const side = presence[e.side];
  return !!(side && Array.isArray(side[e.key]));
}

// The timing law's filter rides the hash (tla: top: tst: tcl:); a new arch is a Back-point, a filter edit
// replaces the entry.
function renderTimingLaw(entered) {
  showTimingLaw(document.getElementById('timingLawHost'), state.timing || {}, {
    parent: lifecycle,
    get viewerArch() { return state.arch || state.archPrimary || null; },
    onState: (st, push) => {
      state.timing = st;
      if (state.view === 'timing') (push ? pushNav : replaceNav)();
    },
  }, entered);
}
function buildTimingHash(arch, op) {
  const parts = [];
  if (state.arch) parts.push('arch:' + encodeURIComponent(state.arch));
  parts.push('view:timing', ...timingHashParts({ arch, op }));
  return '#' + parts.join('/');
}

let ptxMapCtl = null;
function renderPtxCrossRef() {
  const host = document.getElementById('ptxMapHost');
  if (!host) return;
  ensurePtxPresence();
  if (!ptxMapCtl) {
    ptxMapCtl = mountPtxMap(host, {
      parent: lifecycle,
      hrefFocus: (side, key) => buildPtxHash(side, key, state.ptxSearchText),
      hrefAtlasHead: head => (state.opList.some(o => o.name === String(head).split('.')[0]) ? buildAtlasHeadHash(head) : null),
      hrefAtlasPtx: (ptx, op) => (state.opList.some(o => o.name === op) ? buildAtlasPtxHash(op, ptx) : null),
      hrefAtlasOp: op => (state.opList.some(o => o.name === op) ? buildAtlasOpHash(op) : null),
      atlasDoc: op => (state.opList.some(o => o.name === op) ? ptxAtlasDoc(op) : null),
      atlasRoute: ptxAtlasRoute,
      atlasBridge: ptxAtlasBridge,
      follow: followNavHash,
      onFocus: f => { state.ptxFocus = f; pushNav(); },
      onQuery: q => { state.ptxSearchText = q; replaceNav(); },
      onPresence: mode => { state.ptxArchFilter = mode; renderPtxCrossRef(); },
      // An entry the index does not list cannot be compared across SMs: hidden and counted.
      presencePass: e => (ptxIndexed(e, state.ptxPresence || null)
        ? ptxPresencePass(state.ptxArchFilter || 'all', ptxEntryArchs(e), state.arch, newGenBaseNum(state.arch)) : null),
      smStrip: e => {
        const pres = state.ptxPresence || null;
        const has = ptxEntryArchs(e);
        const fleet = pres && Array.isArray(pres.archs) && pres.archs.length ? pres.archs.map(String) : [...new Set([state.arch, ...has])];
        // Absent means absent only where the index could list it (this SM's own artifact is read whole).
        const covered = pres && Array.isArray(pres.covered_archs) && ptxIndexed(e, pres) ? new Set(pres.covered_archs.map(String)) : new Set([...has, state.arch]);
        return { fleet, has, covered };
      },
      pairBadges: (ptx, sass) => renderCoStat(ptx, sass) + renderSuspicionBadge(ptx, sass),
      hasPairExamples: (ptx, sass) => !!(state.ptxCorr?.pair_examples?.[ptx]?.[sass]?.length ||
        state.ptxCorr?.corpus_profiles?.pairs?.[ptx]?.[sass]?.n),
      openPair: showPairExamples,
      probeId: ptxProbeId,
      exampleHtml: renderPxExample,
      archLabel: displayArch,
    });
  }
  const arch = state.arch;
  const corr = state.ptxCorrArch === arch ? state.ptxCorr : null;
  const settled = state.ptxCorrArch === arch && !state.ptxCorrLoading;
  const can = archCapability('ptx', arch);
  const pres = ptxPresenceOptions(corr, state.ptxPresence || null);
  ptxMapCtl.show({
    corr, arch, focus: state.ptxFocus || null, query: state.ptxSearchText || '',
    presMode: pres.value, presOptions: pres.options,
    loading: !corr && can && !settled,
    error: corr ? null : !can ? `${displayArch(arch)} has no PTX correlation.` : settled ? `No PTX correlation could be loaded for ${displayArch(arch)}.` : null,
  });
}

function renderPxExample(e) {
  const rawPtx = String(e.ptx || '').trim();
  const innerPtx = rawPtx.replace(/^\{\s*|\s*\}$/g, '');
  const ptxLines = innerPtx.split(/;\s*/).map(s => s.trim()).filter(Boolean).map(s => s.endsWith(';') ? s : s + ';');
  const ptxBody = ptxLines.length > 1
    ? `<ol class="px-ex-ptx-list">${ptxLines.map(line => `<li><code>${escapeHtml(line)}</code></li>`).join('')}</ol>`
    : `<code class="px-ex-ptx-line">${escapeHtml(ptxLines[0] || rawPtx)}</code>`;
  const src = [e.arch || '', e.src || '', e.cubin || e.file || '', e.addr || ''].filter(Boolean).join(' · ');
  const sassSearch = e.sass ? `<button class="sass-search-btn px-sass-search" data-sass="${escapeHtml(e.sass)}" ` +
      `title="Search the corpus for this instruction, on any registers">⌕</button>` : '';
  const why = e.why ? `<div class="px-ex-why">${escapeHtml(e.why)}${Number.isFinite(Number(e.n))
        ? ` <span class="px-ex-n">· ${Number(e.n).toLocaleString()} row${Number(e.n)===1?'':'s'}</span>` : ''}</div>` : '';
  return `<div class="px-ex">
    ${why}
    <div class="px-ex-row"><span class="px-ex-k">PTX</span><div class="px-ex-val">${ptxBody}</div></div>
    <div class="px-ex-row"><span class="px-ex-k px-ex-k-sass">SASS</span><code class="px-ex-val px-ex-sass">${escapeHtml(e.sass)}</code>${sassSearch}</div>
    ${src ? `<div class="px-ex-src">${escapeHtml(src)}</div>` : ''}
  </div>`;
}

// LINEINFO-exact probe attribution (oracle meta.format 2): exactly what renderProbeExample renders and seq_ptx_lines indexes.
function probePtxStatements(rawPtx) { return String(rawPtx || '').trim().split(/;+\s*/).map(s => s.trim()).filter(Boolean); }

// Anything but lineinfo_exact === true with a well-formed seq_ptx_lines degrades to exact:false;
// target_line is textual, so it may be set while exact is false.
function probeLineMap(r) {
  const seq = Array.isArray(r && r.seq) ? r.seq : [];
  const nStmts = probePtxStatements(r ? (r.ptx_full || r.ptx) : '').length;
  const raw = (r && r.lineinfo_exact === true && Array.isArray(r.seq_ptx_lines) &&
               r.seq_ptx_lines.length === seq.length) ? r.seq_ptx_lines : null;
  const sassToPtx = seq.map((_, i) => {
    const v = raw ? raw[i] : null;
    return Number.isInteger(v) && v >= 1 && v <= nStmts ? v : null;
  });
  const ptxToSass = {};
  sassToPtx.forEach((v, i) => { if (v != null) (ptxToSass[v] = ptxToSass[v] || []).push(i); });
  const t = (r && Number.isInteger(r.target_line) &&
             r.target_line >= 1 && r.target_line <= nStmts) ? r.target_line : null;
  return { exact: !!raw, nStmts, sassToPtx, ptxToSass, targetLine: t,
           targetSeq: t != null ? (ptxToSass[t] || []) : [] };
}

// When lineinfo-exact, the count attributed to the probed statement (the FHFMA probe is 1 instruction, not 4 rows).
function probeInstrCount(r, seqLen) {
  const lm = probeLineMap(r);
  if (lm.exact && seqLen === lm.sassToPtx.length && lm.targetLine != null) { return { n: lm.targetSeq.length, of: seqLen, exact: true }; }
  return { n: seqLen, of: seqLen, exact: false };
}

// The PTX statements plus the full ordered SASS ptxas emitted; oracle-exact lineinfo adds data-pl pins.
function renderProbeExample(r, seq) {
  const rawPtx = String(r.ptx_full || r.ptx || '').trim();
  const lm = probeLineMap(r);
  // `seq` is a filtered view of r.seq, so pins hold only when nothing was filtered.
  const linked = lm.exact && seq.length === lm.sassToPtx.length;
  const ptxLines = probePtxStatements(rawPtx).map(s => s.endsWith(';') ? s : s + ';');
  const ptxBody = ptxLines.length > 1 ? `<ol class="px-ex-ptx-list">${ptxLines.map((line, i) => {
        const n = i + 1;
        const isTarget = lm.targetLine === n;
        let title = '';
        if (linked) {
          const k = (lm.ptxToSass[n] || []).length;
          title = isTarget ? `the probed statement (target) — ${k} SASS instruction${k === 1 ? '' : 's'} lowered from it`
            : (k ? `${k} SASS instruction${k === 1 ? '' : 's'} lowered from this statement`
                 : 'no SASS instruction attributes to this statement (folded into a neighbour or eliminated)');
        } else if (isTarget) { title = 'the probed statement (target)'; }
        return `<li${linked ? ` data-pl="${n}"` : ''}${isTarget ? ' class="px-pl-target"' : ''}` +
          `${title ? ` title="${escapeHtml(title)}"` : ''}><code>${escapeHtml(line)}</code></li>`;
      }).join('')}</ol>` : `<code class="px-ex-ptx-line">${escapeHtml(ptxLines[0] || rawPtx)}</code>`;
  const head = String(r.sass || '');
  const sassBody = `<ol class="px-ex-ptx-list px-probe-seq">${seq.map((s, i) => {
    const asm = String(s[0] || '');
    const hex = String(s[1] || '');
    const pl = linked ? lm.sassToPtx[i] : null;
    const cls = [
      head && asm === head ? 'px-probe-seq-hit' : '',
      linked && pl == null ? 'px-pl-none' : '',
      pl != null && pl === lm.targetLine ? 'px-pl-target' : '',
    ].filter(Boolean).join(' ');
    const titleBits = [];
    if (hex) titleBits.push(hex);
    if (linked) titleBits.push(pl != null ? `lineinfo: lowered from PTX statement ${pl}` : 'no lineinfo attribution (scaffolding/footer)');
    return `<li${cls ? ` class="${cls}"` : ''}${pl != null ? ` data-pl="${pl}"` : ''}` +
      `${titleBits.length ? ` title="${escapeHtml(titleBits.join(' · '))}"` : ''}>` +
      `<code>${escapeHtml(asm)}</code>` +
      `<button class="sass-search-btn px-sass-search" data-sass="${escapeHtml(asm)}" ` +
      `title="Search the corpus for this instruction, on any registers">⌕</button></li>`;
  }).join('')}</ol>`;
  const truncNote = r.seq_truncated
    ? `<div class="px-ex-src px-ex-cap">+${Number(r.seq_truncated).toLocaleString()} more instructions not captured</div>` : '';
  const srcBits = ['synthetic PTX probe · ptxas 13.3', r.seq_arch || '', r.family || ''];
  if (linked) srcBits.push('lineinfo-exact');
  const src = srcBits.filter(Boolean).join(' · ');
  return `<div class="px-ex px-ex-probe${linked ? ' px-lineinfo' : ''}">
    <div class="px-ex-row"><span class="px-ex-k">PTX</span><div class="px-ex-val">${ptxBody}</div></div>
    <div class="px-ex-row"><span class="px-ex-k px-ex-k-sass">SASS</span><div class="px-ex-val">${sassBody}</div></div>
    ${truncNote}
    ${src ? `<div class="px-ex-src px-ex-cap">${escapeHtml(src)}</div>` : ''}
  </div>`;
}

// One delegated pair per pane, so innerHTML re-renders keep it. [data-pl] lights the same index both ways.
function probeHoverSync(el, on) {
  const ex = el.closest('.px-ex-probe.px-lineinfo');
  if (!ex) return;
  const pl = el.getAttribute('data-pl');
  ex.querySelectorAll(`[data-pl="${pl}"]`).forEach(n => n.classList.toggle('px-pl-hover', on));
}
function bindProbeHoverOnce(box) {
  if (!box || box.dataset.plHoverBound) return;
  box.dataset.plHoverBound = '1';
  const hover = hoverLatch(swapPaint(probeHoverSync), { warms: false });
  const at = el => (el && el.closest && box.contains(el) ? el.closest('.px-ex-probe [data-pl]') : null);
  lifecycle.listen(box, 'mouseover', e => hover.set(at(e.target)));
  lifecycle.listen(box, 'mouseout', e => hover.set(at(e.relatedTarget)));
}

// A "pseudo" PTX instruction is a code-gen marker whose SASS is prologue/epilogue (`%SP` stack math, `ret`
// cleanup, EXIT, padding), so its "avg other SASS" badge says nothing about the mapping.
const PSEUDO_PTX_RE_STACK = /%SPL?\b/;
const PSEUDO_PTX_HEADS = new Set(['ret', 'bra.uni']);
function isPseudoPtx(ptxRawText) {
  if (!ptxRawText) return false;
  if (PSEUDO_PTX_HEADS.has(ptxRawText.trim().split(/\s+/, 1)[0])) return true;
  return PSEUDO_PTX_RE_STACK.test(ptxRawText);
}

// Branch and scheduler-gap noise is removed at harvest (strict DWARF row-match): what remains is the
// inherently ambiguous DWARF cases.
function pairSuspicion(ptxKey, sassKey) {
  // Gallery windows illustrate the pair. Badges describe the corpus sample.
  const sample = state.ptxCorr?.corpus_profiles?.pairs?.[ptxKey]?.[sassKey];
  if (sample?.n) {
    const n = sample.n, labelRate = sample.labels / n, pseudoRate = sample.pseudo / n;
    return { score: Math.max(labelRate, pseudoRate), labelRate, pseudoRate,
      snapForward: sample.snapped / n, targetless: sample.empty / n, n };
  }
  if (state.ptxCorr?.corpus_profiles) return null;
  const list = state.ptxCorr?.pair_examples?.[ptxKey]?.[sassKey];
  if (!list || !list.length) return null;
  const ptxHeadPseudo = PSEUDO_PTX_HEADS.has(ptxKey);
  let snapForward = 0, targetLabel = 0, targetless = 0, pseudo = 0;
  for (const e of list) {
    const ctx = e.ptx_ctx || [];
    const target = ctx[e.target_idx];
    if (!target) continue;
    if (target.ptx_raw) {
      snapForward++;
      const t = target.ptx_raw.trim();
      if (t.endsWith(':') || t.startsWith('.') || t === '{' || t === '}') targetLabel++;
    }
    if (!target.sass || !target.sass.length) targetless++;
    if (ptxHeadPseudo || isPseudoPtx(target.ptx)) pseudo++;
  }
  const n = list.length;
  const labelRate = targetLabel / n;
  const pseudoRate = pseudo / n;
  return {
    score: Math.max(labelRate, pseudoRate),
    labelRate, pseudoRate,
    snapForward: snapForward / n,
    targetless: targetless / n,
    n,
  };
}

function renderSuspicionBadge(ptxKey, sassKey) {
  const s = pairSuspicion(ptxKey, sassKey);
  if (!s) return '<span class="px-sub-warn"></span>';
  const reasons = [];
  if (s.labelRate  >= 0.4) reasons.push(`${Math.round(s.labelRate*100)}% of ${s.n} examples' DWARF target was a label / .reg / directive`);
  if (s.pseudoRate >= 0.4) reasons.push(`${Math.round(s.pseudoRate*100)}% of ${s.n} examples' target is a pseudo-PTX (stack-frame setup or ret epilogue) — the attributed SASS is prologue/epilogue code, not a translation`);
  if (s.score >= 0.6) {
    const tip = `Attribution of "${sassKey}" to "${ptxKey}" is almost certainly debug-info noise: ${reasons.join('; ')}.`;
    return `<span class="px-sub-warn warn-hard" title="${escapeHtml(tip)}">!</span>`;
  }
  if (s.score >= 0.2 || s.snapForward >= 0.6) {
    const tip = (reasons.length ? reasons.join('; ')
      : `${Math.round(s.snapForward*100)}% of ${s.n} example groups involved a DWARF snap-forward (original line was a label / .reg / blank)`) + ' — evidence is softer than usual.';
    return `<span class="px-sub-warn warn-soft" title="${escapeHtml(tip)}">!</span>`;
  }
  return '<span class="px-sub-warn"></span>';
}

function renderCoStat(ptxKey, sassKey) {
  const raw = state.ptxCorr?.pair_stats?.[ptxKey]?.[sassKey];
  if (!raw) return '<span class="px-sub-co"></span>';
  const topCoFull = raw.top_co || [];
  const nopCo = topCoFull.find(e => e[0] === 'NOP');
  const topCoNoNop = topCoFull.filter(e => e[0] !== 'NOP');
  const avgRaw = raw.avg_other;
  // Older JSON lacks the server's NOP-excluded average.
  const avg = raw.avg_other_no_nop != null ? raw.avg_other_no_nop : (nopCo ? Math.max(0, avgRaw - nopCo[2]) : avgRaw);
  let cls, label;
  if (avg < 0.2)      { cls = 'px-co-solo'; label = 'solo'; }
  else if (avg < 1.2) { cls = 'px-co-near'; label = `+${avg.toFixed(1)}`; }
  else if (avg < 3)   { cls = 'px-co-mid';  label = `+${avg.toFixed(1)}`; }
  else                { cls = 'px-co-many'; label = `+${avg.toFixed(1)}`; }
  const payload = JSON.stringify({
    ptx: ptxKey, sass: sassKey,
    groups: raw.groups, avg, avgRaw,
    topCo: topCoFull,
    topCoNoNop,
    nopCo: nopCo || null,
  });
  return `<span class="px-sub-co ${cls}" data-co="${escapeHtml(payload)}">${label}</span>`;
}

// The Encoding lab's PTX pair rows, and the hover cards both it and PTX ↔ SASS use.
function bindPtxSearch() {
  ensurePtxCoCard();
  ensureGlobalKeymap();
  // Document-wide, so the row works wherever a pair row is drawn.
  if (!document._ptxRowClickBound) {
    lifecycle.listen(document, 'click', e => {
      if (e.target.closest('.px-sub-link')) return;
      if (e.target.closest('.px-sub-warn')) return;
      const row = e.target.closest('.px-sub-row[data-ptx][data-sass]');
      if (!row) return;
      showPairExamples(row.dataset.ptx, row.dataset.sass);
    });
    // A pointer that rests on what opens a pair's examples, or presses it, fetches them (a few kB), so the
    // click finds them there.
    const opener = e => (e.target instanceof Element ? e.target.closest(EXAMPLE_OPENERS) : null);
    let resting = null;
    lifecycle.listen(document, 'mouseover', e => {
      const el = opener(e);
      lifecycle.cancelTimeout(resting);
      if (el) resting = lifecycle.timeout(() => warmPairExamples(el.dataset.ptx), EXAMPLE_REST_MS);
    });
    lifecycle.listen(document, 'pointerdown', e => { const el = opener(e); if (el) warmPairExamples(el.dataset.ptx); });
    document._ptxRowClickBound = true;
  }
}
// The lab's pair row, the co-occurrence card's button and the PTX ↔ SASS map's button.
const EXAMPLE_OPENERS = '.px-sub-row[data-ptx], .cc-ex-btn[data-ptx], .pm-ex[data-ptx]';
const EXAMPLE_REST_MS = 80;
function warmPairExamples(ptxKey) { ensurePtxExamples(ptxKey).catch(() => {}); }

function ensureGlobalKeymap() {
  if (window._ptxKeymapBound) return;
  window._ptxKeymapBound = true;
  lifecycle.listen(document, 'keydown', e => {
    if (e.key !== 'Escape') return;
    const panel = document.getElementById('ptxExPanel');
    if (panel && panel.style.display !== 'none' && panel.style.display !== '') {
      closePairExamples(panel);
      e.preventDefault();
      e.stopPropagation();
      return;
    }
    // Closing through the latches and tap pins lets the page cool, so a re-hover opens them again.
    for (const id of ['ptxCoCard', 'ptxTripleCard']) {
      const card = document.getElementById(id);
      if (card && card._close) card._close();
      else if (card && card.style.display === 'block') card.style.display = 'none';
    }
  });
}

const HOVER_CARD_GRACE_MS = 260;

// The hover latch ignores taps (tooltips.js), so on touch a tap pins the card at once. The same el again,
// or null, closes it. A re-render that removes the pinned target closes it, so no card stays up over
// nothing holding the page warm.
function tapCard(open, hide) {
  const VT = typeof window !== 'undefined' ? window.KTooltips : null;
  const owner = {};
  let pinned = null, watch = null;
  const close = () => {
    if (pinned === null) return;
    pinned = null;
    if (watch) { watch.disconnect(); watch = null; }
    hide();
    if (VT) VT.markClosed(owner);
  };
  lifecycle.own(close);
  return {
    tap(el) {
      if (!el || el === pinned) { close(); return; }
      pinned = el;
      open(el);
      if (VT) VT.markOpened(owner);
      if (!watch && typeof MutationObserver !== 'undefined') {
        watch = new MutationObserver(lifecycle.guard(() => { if (pinned && !pinned.isConnected) close(); }));
        watch.observe(document.body, { childList: true, subtree: true });
      }
    },
    close,
    // A hover took the card over: no longer pinned, not hidden.
    release() {
      if (pinned === null) return;
      pinned = null;
      if (watch) { watch.disconnect(); watch = null; }
      if (VT) VT.markClosed(owner);
    },
    get value() { return pinned; },
  };
}
// A click that names no pointer (older engines) counts only right after a touch pointerdown, and never
// from the keyboard, so Enter on a focused link long after a tap still follows it.
function clickByTouch(e) {
  if (e.pointerType) return e.pointerType === 'touch';
  const VT = typeof window !== 'undefined' ? window.KTooltips : null;
  return e.detail > 0 && !!(VT && VT.byTouch && VT.byTouch());
}
// A phone-wide card covers what was tapped: move it below or above the target; when neither fits, the
// larger side scrolls inside so the target stays in view for a second tap.
function keepTargetClear(cardEl, target) {
  const r = target.getBoundingClientRect(), c = cardEl.getBoundingClientRect();
  if (c.bottom <= r.top || c.top >= r.bottom || c.right <= r.left || c.left >= r.right) return;
  const vh = window.innerHeight, spaceBelow = vh - 8 - (r.bottom + 6), spaceAbove = r.top - 6 - 8;
  if (c.height <= spaceBelow) { cardEl.style.top = (r.bottom + 6) + 'px'; return; }
  if (c.height <= spaceAbove) { cardEl.style.top = (r.top - 6 - c.height) + 'px'; return; }
  const below = spaceBelow >= spaceAbove;
  cardEl.style.maxHeight = Math.max(0, below ? spaceBelow : spaceAbove) + 'px';
  cardEl.style.overflowY = 'auto';
  cardEl.style.top = (below ? r.bottom + 6 : 8) + 'px';
}
function resetCardCap(cardEl) { cardEl.style.maxHeight = ''; cardEl.style.overflowY = ''; }

function ensurePtxCoCard() {
  if (document.getElementById('ptxCoCard')) return;
  const card = document.createElement('div');
  card.id = 'ptxCoCard';
  card.className = 'ptx-co-card';
  card.style.display = 'none';
  document.body.appendChild(card);
  bindProbeHoverOnce(card);

  const page = document.body;
  const show = (el) => {
    let data;
    try { data = JSON.parse(el.dataset.co); } catch { return; }
    card.classList.remove('ptx-probe-card');
    delete card.dataset.probeFor;
    const { ptx, sass, groups, avg, avgRaw, topCo, nopCo } = data;
    warmPairExamples(ptx);              // the card's rows and its button open this PTX key's examples
    const verdict = avg < 0.2 ? '<span class="verdict-solo">likely 1:1 translation — SASS is alone in the PTX-line group</span>'
      : avg < 1.2 ? '<span class="verdict-near">small fan-out — a couple of companion ops</span>' : avg < 3
      ? '<span class="verdict-mid">moderate cluster — setup/spill likely around this SASS</span>'
      : '<span class="verdict-many">heavy cluster — SASS is surrounded by overhead</span>';
    const hasTriples = state.ptxCorr?.triple_examples?.[ptx]?.[sass] || {};
    const observations = state.ptxCorr?.corpus_profiles?.triples?.[ptx]?.[sass];
    const rows = topCo.slice(0, 8).map(([s, cnt, pct]) => {
      const isNop = s === 'NOP';
      const hasEx = !!(hasTriples[s] || observations?.[s]);
      const dataTriple = hasEx
        ? `data-triple-ptx="${escapeHtml(ptx)}" data-triple-sass="${escapeHtml(sass)}" data-triple-other="${escapeHtml(s)}"` : '';
      return `
      <div class="cc-row${isNop ? ' is-nop' : ''}${hasEx ? ' cc-has-ex' : ''}" ${dataTriple}>
        <span class="cc-sass">${escapeHtml(s)}${isNop ? ' <span class="cc-nop-tag">padding</span>' : ''}</span>
        <span class="cc-bar"><span style="width:${Math.min(100, pct * 100).toFixed(1)}%"></span></span>
        <span class="cc-pct">${(pct * 100).toFixed(pct >= 0.1 ? 1 : 2)}%</span>
        <span class="cc-n">${cnt.toLocaleString()}</span>
      </div>`;
    }).join('') || '<div class="cc-empty">no other SASS in these groups</div>';
    const nopLine = nopCo
      ? `<div class="cc-nop">avg excludes NOP (${(nopCo[2]*100).toFixed(1)}% of groups had NOP padding — raw avg with NOP: ${avgRaw.toFixed(2)})</div>`
      : '';
    const exN = (state.ptxCorr?.pair_examples?.[ptx]?.[sass] || []).length;
    const sampleCount = state.ptxCorr?.corpus_profiles?.pairs?.[ptx]?.[sass]?.n || 0;
    const exampleLabel = exN ? `Show ${exN} example group${exN === 1 ? '' : 's'}` : 'Show opcode counts';
    const exBtn = exN || sampleCount
      ? `<button class="cc-ex-btn" data-ptx="${escapeHtml(ptx)}" data-sass="${escapeHtml(sass)}">${exampleLabel} →</button>`
      : '';
    card.innerHTML = `
      <div class="cc-head">
        <span class="cc-ptx">${escapeHtml(ptx)}</span>
        <span class="cc-arrow">→</span>
        <span class="cc-sass-name">${escapeHtml(sass)}</span>
      </div>
      <div class="cc-stats">
        <div><span class="cc-label">groups</span><span class="cc-val">${groups.toLocaleString()}</span></div>
        <div><span class="cc-label">avg other SASS</span><span class="cc-val">${avg.toFixed(2)}</span></div>
      </div>
      <div class="cc-verdict">${verdict}</div>
      <div class="cc-title">Most common co-occurring SASS</div>
      <div class="cc-table">${rows}</div>
      ${nopLine}
      <div class="cc-actions">${exBtn}</div>
    `;
    const r = el.getBoundingClientRect();
    card.style.display = 'block';
    const cw = card.offsetWidth || 320;
    const ch = card.offsetHeight || 220;
    let left = r.right + 10;
    if (left + cw > window.innerWidth - 8) left = r.left - cw - 10;
    if (left < 8) left = 8;
    let top = r.top - 8;
    if (top + ch > window.innerHeight - 8) top = window.innerHeight - ch - 8;
    if (top < 8) top = 8;
    card.style.left = left + 'px';
    card.style.top = top + 'px';
  };
  // Re-hovering the shown row only cancels the pending hide, so crossing child spans does not flicker.
  const showProbe = (rowEl) => {
    const id = rowEl.dataset.probeEx;
    if (card.dataset.probeFor === id && card.style.display === 'block') return;
    const rec = _probeHoverData.get(id);
    if (!rec) return;
    card.classList.add('ptx-probe-card');
    card.dataset.probeFor = id;
    card.innerHTML = renderProbeExample(rec.r, rec.seq);
    card.scrollTop = 0;
    const r = rowEl.getBoundingClientRect();
    card.style.display = 'block';
    const cw = card.offsetWidth || 620;
    const ch = card.offsetHeight || 320;
    let left = r.left;
    if (left + cw > window.innerWidth - 8) left = window.innerWidth - cw - 8;
    if (left < 8) left = 8;
    let top = r.bottom + 6;
    if (top + ch > window.innerHeight - 8) top = r.top - ch - 6;
    if (top < 8) top = 8;
    card.style.left = left + 'px';
    card.style.top = top + 'px';
  };
  // The card stays up for HOVER_CARD_GRACE_MS so the pointer can reach it, and holds itself while hovered.
  const showFor = el => {
    const t = document.getElementById('ptxTripleCard');
    if (t && t._tap) t._tap.close();
    resetCardCap(card);
    if (el.matches('.px-sub-co[data-co]')) show(el); else showProbe(el);
  };
  const tap = card._tap = tapCard(el => { showFor(el); keepTargetClear(card, el); },
    () => { card.style.display = 'none'; });
  const hover = card._hover = hoverLatch(el => {
    if (!el) { card.style.display = 'none'; return; }
    tap.release();
    showFor(el);
    // Hovering over the co-occurrence badge must leave the examples button beside it clickable.
    const row = el.closest('.pm-row.cp');
    if (row) keepTargetClear(card, row);
  }, { grace: HOVER_CARD_GRACE_MS });
  card._close = () => { hover.now(); tap.close(); };
  lifecycle.listen(page, 'mouseover', e => {
    if (card.contains(e.target)) return;
    hover.set(e.target.closest('.px-sub-co[data-co], [data-probe-ex]'));
  });
  lifecycle.listen(page, 'mouseout', e => { if (!e.relatedTarget) hover.set(null); });
  lifecycle.listen(card, 'mouseenter', () => { if (hover.value) hover.set(hover.value); });
  lifecycle.listen(card, 'mouseleave', () => hover.set(null));
  lifecycle.listen(card, 'click', e => {
    const btn = e.target.closest('.cc-ex-btn');
    if (!btn) return;
    showPairExamples(btn.dataset.ptx, btn.dataset.sass);
    card._close();
  });

  ensureTripleCard(card);
  bindPtxCardTaps(card);
}

// The tap does nothing else: the lab's pair row under a badge would open the example modal, which the
// card's own button still does. A second tap on a probe row that is a link follows it.
function bindPtxCardTaps(card) {
  const t = document.getElementById('ptxTripleCard');
  lifecycle.listen(document, 'click', e => {
    if (!clickByTouch(e)) return;
    const el = e.target instanceof Element ? e.target : null;
    const swallow = () => { e.preventDefault(); e.stopPropagation(); };
    const row = el && el.closest('#ptxCoCard .cc-row.cc-has-ex[data-triple-sass]');
    if (row) { swallow(); t._tap.tap(row); return; }
    if (!(el && t.contains(el))) t._tap.tap(null);
    const target = el && !card.contains(el) ? el.closest('.px-sub-co[data-co], [data-probe-ex]') : null;
    if (target) {
      if (target === card._tap.value && target.matches('a[href]')) { card._tap.close(); return; }
      swallow();
      card._tap.tap(target);
      return;
    }
    if (!(el && (card.contains(el) || t.contains(el)))) card._tap.tap(null);
  }, true);
  // A scroll outside a pinned card leaves it pointing at nothing.
  lifecycle.listen(document, 'scroll', e => {
    const at = e.target instanceof Element ? e.target : null;
    if (!(at && (card.contains(at) || t.contains(at)))) { card._tap.close(); t._tap.close(); }
  }, true);
}

function ensureTripleCard(parentCard) {
  if (document.getElementById('ptxTripleCard')) return;
  const t = document.createElement('div');
  t.id = 'ptxTripleCard';
  t.className = 'ptx-triple-card';
  t.style.display = 'none';
  document.body.appendChild(t);

  const showFor = (row) => {
    const p = row.dataset.triplePtx;
    const s = row.dataset.tripleSass;
    const o = row.dataset.tripleOther;
    if (!ptxExamplesReady(p)) {         // asked for when the card under this row opened: show when they land
      t.style.display = 'none';
      ensurePtxExamples(p).then(lifecycle.guard(() => {
        if (tap.value === row) { showFor(row); keepTargetClear(t, row); } else if (hover.value === row) showFor(row);
      }), () => {});
      return;
    }
    const list = state.ptxCorr?.triple_examples?.[p]?.[s]?.[o] || [];
    const stats = state.ptxCorr?.corpus_profiles?.triples?.[p]?.[s]?.[o];
    if (!list.length && !stats?.length) { t.style.display = 'none'; return; }
    const blocks = list.map((ex, i) => {
      const lines = ex.sass_group.map(([addr, text]) => {
        const head = sassHead(text);
        const cls = head === s ? 'tc-sass tc-target' : head === o ? 'tc-sass tc-other' : 'tc-sass';
        return `<div class="${cls}"><span class="tc-addr">0x${addr.toString(16).padStart(4,'0')}</span><code>${escapeHtml(text)}</code></div>`;
      }).join('');
      return `<div class="tc-block">
        <div class="tc-cubin">#${i+1} · ${escapeHtml(ex.cubin || '')}</div>
        <div class="tc-ptx"><span class="tc-k">PTX</span><code>${escapeHtml(ex.ptx)}</code></div>
        ${lines}
      </div>`;
    }).join('');
    t.innerHTML = `
      <div class="tc-head">
        <span class="tc-target-name">${escapeHtml(s)}</span>
        <span class="tc-plus">+</span>
        <span class="tc-other-name">${escapeHtml(o)}</span>
        <span class="tc-for">under</span>
        <span class="tc-ptx-name">${escapeHtml(p)}</span>
      </div>
      <div class="tc-legend">${stats ? 'Opcode counts per sampled group' :
        '<span class="tc-legend-target">target</span> · <span class="tc-legend-other">co-occurring</span> · siblings shown dimmer'}</div>
      <div class="tc-blocks">${profileRows(stats, s, o)}${blocks}</div>`;
    const r = row.getBoundingClientRect();
    t.style.display = 'block';
    const cw = t.offsetWidth || 460;
    const ch = t.offsetHeight || 300;
    let left = r.right + 12;
    if (left + cw > window.innerWidth - 8) left = r.left - cw - 12;
    if (left < 8) left = 8;
    let top = r.top - 4;
    if (top + ch > window.innerHeight - 8) top = window.innerHeight - ch - 8;
    if (top < 8) top = 8;
    t.style.left = left + 'px';
    t.style.top = top + 'px';
  };

  const tap = t._tap = tapCard(row => { resetCardCap(t); showFor(row); keepTargetClear(t, row); },
    () => { t.style.display = 'none'; });
  const hover = t._hover = hoverLatch(row => {
    if (!row) { t.style.display = 'none'; return; }
    tap.release();
    resetCardCap(t);
    showFor(row);
  }, { grace: HOVER_CARD_GRACE_MS });
  t._close = () => { hover.now(); tap.close(); };
  lifecycle.listen(parentCard, 'mouseover', e => hover.set(e.target.closest('.cc-row.cc-has-ex[data-triple-sass]')));
  lifecycle.listen(parentCard, 'mouseout', e => { if (!parentCard.contains(e.relatedTarget)) hover.set(null); });
  lifecycle.listen(t, 'mouseenter', () => { if (hover.value) hover.set(hover.value); });
  lifecycle.listen(t, 'mouseleave', () => hover.set(null));
}

function sassCountInExample(ex) {
  if (ex.ptx_ctx && ex.ptx_ctx.length) {
    const seen = new Set();
    for (const row of ex.ptx_ctx) { for (const [addr] of (row.sass || [])) seen.add(addr); }
    return seen.size;
  }
  return (ex.sass_group || []).length;
}

function profileRows(groups, target, other) {
  return (groups || []).map(([n, counts]) => {
    const ops = counts.map(([op, count]) => {
      const label = escapeHtml(op) + (count > 1 ? ' × ' + Number(count) : '');
      return op === target || op === other ? '<b>' + label + '</b>' : label;
    });
    return `<div class="tc-block"><code>${ops.join(' · ')}</code>
      <span class="tc-cubin">${n === 1 ? '1 group' : Number(n) + ' groups'}</span></div>`;
  }).join('');
}

function showPairExamples(ptxKey, sassKey) {
  const corr = state.ptxCorr;
  const list = corr?.pair_examples?.[ptxKey]?.[sassKey] || [];
  const sample = corr?.corpus_profiles?.pairs?.[ptxKey]?.[sassKey];
  let panel = document.getElementById('ptxExPanel');
  if (!panel) {
    panel = document.createElement('div');
    panel.id = 'ptxExPanel';
    panel.className = 'ptx-ex-panel';
    document.body.appendChild(panel);
    lifecycle.listen(panel, 'click', e => {
      if (e.target === panel || e.target.classList.contains('ex-close')) closePairExamples(panel);
    });
  }
  closePairExamples(panel, false);
  const opening = panel._opening = {};
  if (!list.length && !sample?.n) {
    panel.innerHTML = `<div class="ptx-ex-inner"><button class="ex-close" aria-label="Close">×</button>
      <h3>${escapeHtml(ptxKey)} → ${escapeHtml(sassKey)}</h3>
      <p class="ex-empty">No example groups captured for this pair.</p></div>`;
    panel.style.display = 'flex';
    return;
  }
  if (!ptxExamplesReady(ptxKey)) {
    // The frame at once, and the windows when they land (usually already asked for by the resting pointer).
    const note = text => {
      panel.innerHTML = `<div class="ptx-ex-inner"><button class="ex-close" aria-label="Close">×</button>
        <h3>${escapeHtml(ptxKey)} <span class="ex-arrow">→</span> ${escapeHtml(sassKey)}</h3>
        <p class="ex-empty">${text}</p></div>`;
    };
    // Still this opening: no later one, and not closed. A table that an arch switch replaced takes its frame along.
    const open = () => {
      if (panel._opening !== opening || panel.style.display !== 'flex') return false;
      if (state.ptxCorr !== corr) closePairExamples(panel);
      return state.ptxCorr === corr;
    };
    note(`Loading ${list.length} example group${list.length === 1 ? '' : 's'}…`);
    panel.style.display = 'flex';
    ensurePtxExamples(ptxKey).then(lifecycle.guard(() => { if (open()) showPairExamples(ptxKey, sassKey); }),
      lifecycle.guard(err => {
        if (open()) note(err && err.status === 409 ? 'This table has changed on the server. Reload the page to see its example groups.'
          : 'The example groups could not be loaded. Close this and open it again to retry.');
      }));
    return;
  }
  // Shortest first, so the reader starts with the cleanest windows.
  const sortedList = [...list].sort((a, b) => sassCountInExample(a) - sassCountInExample(b));
  const blocks = sortedList.map((ex, i) => renderPairExampleBlock(ex, i, ptxKey, sassKey)).join('');
  panel.innerHTML = `<div class="ptx-ex-inner"><button class="ex-close" aria-label="Close">×</button>
    <h3>${escapeHtml(ptxKey)} <span class="ex-arrow">→</span> ${escapeHtml(sassKey)}</h3>
    ${sample?.n ? `<div class="ex-block"><div class="ex-meta">Historical opcode counts</div>
      <p class="ex-hint">Each row counts the opcodes attributed to one PTX operation.
      Groups with the same counts share a row. The order of execution is omitted.</p>
      ${profileRows(sample.groups, sassKey, null)}</div>` : ''}
    ${!list.length ? '' : `<p class="ex-hint">${list.length} ${corr.corpus_profiles ? 'demo' : 'random'} example group${list.length===1?'':'s'} from the
    <code>.nv_debug_line_sass</code> mapping, ordered <b>shortest SASS window first</b>.
    Each window is <b>collapsed to a tight band around the target by default</b> — use
    <b>“expand window”</b> per example to reveal the full captured context.
    Top panel: PTX window around the target (★, at most ±5 shown).
    <b>Hover any PTX row</b> — including the ★ target — for its attributed SASS,
    anchored at your cursor so PTX and SASS stay visible together.
    Bottom panel: all SASS from the window, sorted by address, each tagged with a
    <span class="pl-pill pl-p2">PTX·</span> pill so you can see which PTX line attributed it at a
    glance. <b>Hover a SASS row</b> for its PTX text. Target rows highlighted green.</p>`}
    ${blocks}
  </div>`;
  panel.style.display = 'flex';
  panel.querySelectorAll('.ex-expand-btn').forEach(btn => {
    lifecycle.listen(btn, 'click', e => {
      e.stopPropagation();
      const block = btn.closest('.ex-block');
      if (!block) return;
      const expanded = block.classList.toggle('is-expanded');
      btn.textContent = expanded ? btn.dataset.expandedLabel : btn.dataset.collapsedLabel;
      // Each panel title carries both states as data-attrs.
      block.querySelectorAll('.ex-panel-title[data-collapsed-title]').forEach(t => {
        t.textContent = expanded ? t.dataset.expandedTitle : t.dataset.collapsedTitle;
      });
    });
  });
  const hover = pairExampleHover(panel);
  panel.querySelectorAll('.ex-ptx-row').forEach(ptxRow => {
    lifecycle.listen(ptxRow, 'mouseenter', e => {
      hover.enterX.set(ptxRow, e.clientX);
      hover.dim.set(ptxRow);
      hover.pop.set(ptxRow);
    });
    lifecycle.listen(ptxRow, 'mouseleave', () => { hover.dim.set(null); hover.pop.set(null); });
  });
}

// Both hovers are keyed by the PTX row: the dim (a highlight) and the row's SASS popover (a card).
function pairExampleHover(panel) {
  if (panel._exHover) return panel._exHover;
  const enterX = new WeakMap();
  const dim = hoverLatch(ptxRow => {
    panel.querySelectorAll('.ex-block.is-ptx-hover').forEach(b => b.classList.remove('is-ptx-hover'));
    panel.querySelectorAll('.is-ptx-hover-match, .is-ptx-hover-other')
      .forEach(r => r.classList.remove('is-ptx-hover-match', 'is-ptx-hover-other'));
    const block = ptxRow && ptxRow.closest('.ex-block');
    if (!block) return;
    const idx = ptxRow.dataset.ptxIdx;
    block.classList.add('is-ptx-hover');
    block.querySelectorAll('.ex-sass-row').forEach(r => {
      r.classList.toggle('is-ptx-hover-match', r.dataset.ptxIdx === idx);
      r.classList.toggle('is-ptx-hover-other', r.dataset.ptxIdx !== idx);
    });
  }, { warms: false });
  const pop = hoverLatch(swapPaint((ptxRow, on) => {
    if (!on) { ptxRow.classList.remove('ex-hover-open'); return; }
    // The modal can close inside the cold delay.
    if (!ptxRow.offsetParent) return;
    // Anchored where the pointer entered the row, clamped to viewport and modal; it must not chase the cursor.
    const popEl = ptxRow.querySelector('.ex-ptx-hover');
    if (!popEl) return;
    const clientX = enterX.get(ptxRow) ?? ptxRow.getBoundingClientRect().left;
    ptxRow.classList.add('ex-hover-open');
    const rowRect = ptxRow.getBoundingClientRect();
    const innerEl = panel.querySelector('.ptx-ex-inner');
    const innerRect = innerEl ? innerEl.getBoundingClientRect() : rowRect;
    const minLeft = Math.max(8, innerRect.left + 8);
    const maxRight = Math.min(window.innerWidth - 8, innerRect.right - 8);
    // Cap before measuring: the CSS ceiling can exceed the clampable span inside the modal.
    popEl.style.maxWidth = Math.max(0, maxRight - minLeft) + 'px';
    const w = popEl.offsetWidth;
    const left = Math.max(minLeft, Math.min(clientX, maxRight - w));
    popEl.style.left = (left - rowRect.left) + 'px';
  }));
  return (panel._exHover = { dim, pop, enterX });
}
// Dropping what the hovers lit lets the page cool.
function closePairExamples(panel, hide = true) {
  if (panel._exHover) { panel._exHover.dim.now(); panel._exHover.pop.now(); }
  if (hide) panel.style.display = 'none';
}

// Labels, braces and directives show up when DWARF pointed past code.
function isPtxRawNoise(s) {
  if (!s) return true;
  const t = s.trim();
  if (!t) return true;
  if (t === '}' || t === '{') return true;
  if (t.startsWith('{ // callseq') || t.startsWith('} // callseq')) return true;
  if (t.endsWith(':')) return true;
  if (t.startsWith('.')) return true;
  return false;
}

// Two panels: the PTX window capped to +-PTX_EX_WIN around the target, and the flat SASS window, unique by address.
function renderPairExampleBlock(ex, i, ptxKey, sassKey) {
  const fullCtx = ex.ptx_ctx;
  if (!fullCtx || !fullCtx.length) {
    // Old JSONs without ptx_ctx.
    const sassLines = (ex.sass_group || []).map(([addr, text]) => {
      const isTarget = sassOpcodeMatch(text, sassKey);
      const cls = isTarget ? 'ex-sass-line hit' : 'ex-sass-line';
      return `<div class="${cls}"><span class="ex-addr">0x${(addr).toString(16).padStart(4,'0')}</span><code>${escapeHtml(text)}</code></div>`;
    }).join('');
    return `<div class="ex-block">
      <div class="ex-meta">#${i+1} · ${escapeHtml(ex.cubin || '?')}</div>
      <div class="ex-ptx"><span class="ex-k">PTX</span><code>${escapeHtml(ex.ptx)}</code></div>
      <div class="ex-sass-group">${sassLines}</div>
    </div>`;
  }

  // The harvest window is +-CTX_WIN; display at most +-PTX_EX_WIN, collapsed to +-EX_NEAR (`ex-row-far` beyond).
  const PTX_EX_WIN = 5;
  const EX_NEAR = 2;
  const fullTIdx = ex.target_idx || 0;
  const lo = Math.max(0, fullTIdx - PTX_EX_WIN);
  const ctx = fullCtx.slice(lo, Math.min(fullCtx.length, fullTIdx + PTX_EX_WIN + 1));
  const tIdx = fullTIdx - lo;
  const isFar = ri => Math.abs(ri - tIdx) > EX_NEAR;
  const radius = Math.max(tIdx, ctx.length - 1 - tIdx);

  const ptxRowsHtml = ctx.map((row, ri) => {
    const isTarget = ri === tIdx;
    const sassCount = (row.sass || []).length;
    const sassPreview = (row.sass || []).map(([addr, text]) =>
      `<div class="ex-sass-line"><span class="ex-addr">0x${addr.toString(16)}</span><code>${escapeHtml(text)}</code></div>`
    ).join('') || '<div class="ex-sass-empty">—</div>';
    const rawShow = row.ptx_raw && !isPtxRawNoise(row.ptx_raw);
    const rawHtml = rawShow
      ? `<div class="ex-raw" title="The DWARF line before snap-forward: ptxas emitted imprecise debug info for this SASS range">raw: <code>${escapeHtml(row.ptx_raw)}</code></div>`
      : '';
    // Every row, the target included, shows its SASS in a popover, keeping PTX and SASS visible together.
    const inlineSassBlock = `<div class="ex-ptx-hover">${sassPreview}</div>`;
    // Labelled by window position, so the target is always PTX5/green.
    const pillIdx = 5 + ri - tIdx;
    const pillLabel = isTarget ? `★PTX${pillIdx}` : `PTX${pillIdx}`;
    const farCls = isFar(ri) ? ' ex-row-far' : '';
    return `<div class="ex-ptx-row pl-row${isTarget ? ' is-target' : ''}${farCls}" data-ptx-idx="${ri}" data-native-tip>
      <span class="pl-pill pl-p${pillIdx}${isTarget ? ' is-target' : ''}">${pillLabel}</span>
      <code class="ex-ptx-text">${escapeHtml(row.ptx)}</code>
      <span class="ex-ptx-count">${sassCount}×</span>
      ${rawHtml}
      ${inlineSassBlock}
    </div>`;
  }).join('');

  const allSass = [];
  const byAddr = new Map();
  for (let ri = 0; ri < ctx.length; ri++) {
    const row = ctx[ri];
    for (const [addr, text] of (row.sass || [])) {
      if (byAddr.has(addr)) continue;
      byAddr.set(addr, true);
      allSass.push({ addr, text, ptxIdx: ri, ptxText: row.ptx });
    }
  }
  allSass.sort((a, b) => a.addr - b.addr);

  let hiddenSassRows = 0;
  const sassRowsHtml = allSass.length ? allSass.map(s => {
        // Three decoupled signals: isPairMatch (opcode matches sassKey, whichever PTX line it came from),
        // isTargetPtxAttr (attributed to the target PTX), isHit (both).
        const isPairMatch = sassOpcodeMatch(s.text, sassKey);
        const isTargetPtxAttr = s.ptxIdx === tIdx;
        const isHit = isPairMatch && isTargetPtxAttr;
        const isFarRow = isFar(s.ptxIdx) && !isPairMatch;
        if (isFarRow) hiddenSassRows++;
        const cls = [
          'ex-sass-row',
          isHit ? 'hit' : '',
          isTargetPtxAttr ? 'is-target-row' : '',
          isPairMatch ? 'is-pair-target' : '',
          // Collapses with the PTX panel unless it is the pair target.
          isFarRow ? 'ex-row-far' : '',
        ].filter(Boolean).join(' ');
        const sPill = 5 + s.ptxIdx - tIdx;
        const pill = isTargetPtxAttr ? `★PTX${sPill}` : `PTX${sPill}`;
        const pairBadge = isPairMatch && !isHit
          ? ` <span class="ex-pair-badge" title="Matches the pair's target SASS (${escapeHtml(sassKey)}), but DWARF attributed it to a non-★ PTX line: typical of co-occurring or clustered mappings">pair</span>`
          : '';
        return `<div class="${cls}" data-ptx-idx="${s.ptxIdx}"
                     title="PTX: ${escapeHtml(s.ptxText)}">
          <span class="ex-addr">0x${s.addr.toString(16).padStart(4,'0')}</span>
          <span class="pl-pill pl-p${sPill}${isTargetPtxAttr ? ' is-target' : ''}">${pill}</span>
          <code class="ex-sass-text">${escapeHtml(s.text)}</code>
          ${pairBadge}
          <button class="sass-search-btn ex-sass-search" data-sass="${escapeHtml(s.text)}" title="Search the corpus for this instruction, on any registers">⌕</button>
        </div>`;
      }).join('') : '<div class="ex-sass-empty">(no SASS in window)</div>';

  const farPtxCount = ctx.reduce((n, _r, ri) => n + (isFar(ri) ? 1 : 0), 0);
  const prov = [ex.arch, ex.src].filter(Boolean).map(escapeHtml).join(' · ');
  const collapsedLabel = `▸ expand window to ±${radius} (+${farPtxCount} PTX line${farPtxCount===1?'':'s'})`;
  const expandBtn = farPtxCount > 0
    ? `<button class="ex-expand-btn" data-collapsed-label="${collapsedLabel}" data-expanded-label="▾ collapse window to ±${EX_NEAR}">${collapsedLabel}</button>`
    : '';
  // Both titles swap with the expand toggle, so "showing X of Y" never describes the other state.
  const ptxTitleFull = `PTX window · ±${radius}`;
  const ptxTitle = farPtxCount > 0 ? `PTX window · showing ±${EX_NEAR} of ±${radius}` : ptxTitleFull;
  const sassTitleFull = `SASS window · ${allSass.length} address${allSass.length === 1 ? '' : 'es'}, sorted`;
  const sassTitle = hiddenSassRows > 0
    ? `SASS window · showing ${allSass.length - hiddenSassRows} of ${allSass.length} addresses (far rows collapsed)` : sassTitleFull;
  return `<div class="ex-block">
    <div class="ex-meta">#${i+1}${prov ? ' · <span class="ex-prov">' + prov + '</span>' : ''} · ${escapeHtml(ex.cubin || '?')}</div>
    ${expandBtn}
    <div class="ex-panel-title" data-collapsed-title="${escapeHtml(ptxTitle)}" data-expanded-title="${escapeHtml(ptxTitleFull)}">${ptxTitle}</div>
    <div class="ex-ptx-panel">${ptxRowsHtml}</div>
    <div class="ex-panel-title" data-collapsed-title="${escapeHtml(sassTitle)}" data-expanded-title="${escapeHtml(sassTitleFull)}">${sassTitle}</div>
    <div class="ex-sass-panel">${sassRowsHtml}</div>
  </div>`;
}

function sassOpcodeMatch(sassText, key) {
  const head = sassHead(sassText);
  return head === key || head.startsWith(key + '.');
}

function renderVariantSamples(v) {
  const smap = state.samples;
  if (!smap) return '';
  // Only this variant's own cache rows are its evidence.
  const key = bitSampleKey(v);
  const s = smap[key];
  if (!s) return '';
  const generated = s.source === 'schema';
  const title = generated ? 'Generated examples' : 'Cache evidence';
  let html = `<div class="section" data-collapse-key="cache-evidence"><h3>${title}${s.parser_key ? ` (parser key: ${escapeHtml(s.parser_key)})` : ''}</h3>`;
  if (generated) {
    html += '<p class="landing-note">These examples come from the schema. The decoder and nvdisasm agree on each word. Click a row to inspect its bits. Use Corpus Search to find compiler output.</p>';
  } else {
    if (!s.cache_rows) {
      html += `<div class="table-grid"><div class="row"><span class="v" style="color: var(--fg-2)">No cached encodings for this variant — can't verify ptxas-emitted bytes.</span></div></div>`;
      html += '</div>';
      return html;
    }
    html += `<div class="table-grid">`;
    html += `<div class="row"><span class="k">cached rows</span><span class="v">${s.cache_rows}</span><span class="b">${s.examples && s.examples.length ? `${s.examples.length} shown below` : 'none shown'}</span></div>`;
    if (s.sample_ic) {
      html += `<div class="row"><span class="k">canonical ic</span><span class="v">${s.sample_ic}</span><span class="b">105-bit</span></div>`;
    }
    html += `</div>`;
  }
  if (s.examples && s.examples.length) {
    html += `<div class="samples-list">`;
    for (const ex of s.examples) {
      const modis = (ex.modifiers || []).length ? ex.modifiers.map(m => `<span class="pill${isPlaceholderToken(m) ? ' pill-rsv' : ''}"${isPlaceholderToken(m) ? ' title="Reserved or underived placeholder, not a real ISA token"' : ''}>${escapeHtml(m)}</span>`).join('') : '<span class="pill empty">ø</span>';
      // Shown as nvdisasm lo||hi; data-ic keeps the raw BE hex.
      const icBE = BigInt(ex.ic_hex);
      const icLo = (icBE & ((1n << 64n) - 1n)).toString(16).padStart(16, '0');
      const icHi = ((icBE >> 64n) & ((1n << 64n) - 1n)).toString(16).padStart(16, '0');
      const icNS = '0x' + icLo + icHi;
      html += `<div class="sample-row clickable" data-ic="${ex.ic_hex}" title="Load this encoding into the bit layout. The hex is in NSight Compute / nvdisasm lo||hi order.">
        <div class="sample-disasm">${escapeHtml(ex.disasm)}</div>
        <div class="sample-ic">${icNS}</div>
        <div class="sample-mods">${modis}</div>
      </div>`;
    }
    html += `</div>`;
  }
  html += `</div>`;
  return html;
}

export { bindPtxSearch, buildTimingHash, closePairExamples, enterVizFullscreen, exitVizFullscreen,
  findKernelContext, initVizFullscreen, onVizToggleChange, ptxMapCtl, renderCoStat, renderPtxCrossRef,
  renderSearchPager, renderSuspicionBadge, renderTimingLaw, renderVariantSamples, sassHead, showPairExamples,
  vizFsState };
