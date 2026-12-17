// Navigation: the hash in and out, views, the sidebar and the instruction drawer, correlation loading.
import { decoderRequests } from '../hex.mjs';
import { hashParts as timingHashParts, hideTimingLaw, isTimingPart, parseParts as timingParseParts } from '../timing_law.js?v=timing_law_v1';
import { _internals as atlasPure } from '../atlas.js?v=atlas_v1';
import { DATA_VER, FETCH_TIMEOUT_MS, archAssetUrl, archCapability, archManifestFirst, bestViewForArch,
  escapeHtml, lifecycle, lsGet, lsSet, ptxCorrCache, state, tileirCache, viewAvailable, xrayState } from './core.js';
import { renderCutilePage } from './cutile.js';
import { unpackSchema } from './schema_pack.js';
import { archSwitchFailedNotice, defaultVariantKey, renderSidebar, selectOp, switchArch, viewUnavailableNotice, withSchema } from './arch.js';
import { atlasShown, clearDetailPanel, detailMode, labTabLit, renderDetail, syncDetailMode, viewerVk } from './detail.js';
import { attestArchIndex, attestAvailable } from './evidence.js';
import { applySearchHashQuery, corpusSearchHashParts, initCorpusSearch, searchHashPart, searchQueryFromHash } from './corpus.js';
import { doIsaSearch, initIsaSearch } from './isa.js';
import { modcomboNormalize, modcomboTray } from './modcombo.js';
import { exitVizFullscreen, renderPtxCrossRef, renderTimingLaw, vizFsState } from './ptx.js';
import { renderBitmapView, runHexDecoder } from './decode.js';
import { initXrayView, xrayApplyHashIc, xrayClear } from './xray.js';

function applySidebarState() {
  const pref = lsGet('sidebarHidden'); // 'yes' | 'no' | null
  document.body.classList.toggle('sidebar-hidden', pref === 'yes');
  document.body.classList.toggle('sidebar-shown',  pref === 'no');
  updateSidebarButton();
}

// The one detail panel node is reparented, never cloned, so its sub-ids stay unique. Back on the Instruction Atlas
// page it goes before the SASS Static Check's dock: the grid places them in that order, so a panel put back after
// the dock moved the dock to the middle (Right) or the top (Bottom) once the drawer had been used.

function opLinkTarget(view) { return (view === 'browse' || view === 'bits') ? 'inline' : 'drawer'; }
// The header ☰ is the instruction list on every view. On the Instruction Atlas page it shows or
// hides the list's column; over any other view the one .sidebar node moves into <main> and slides in from the
// left, and a click in it goes to that instruction's page (its atlas or Encoding lab), never into the drawer.
function listOverView(view) { return view !== 'browse'; }
function listOverOpen() { return document.body.classList.contains('list-over'); }
function openListOver() {
  const list = document.querySelector('.sidebar'), main = document.querySelector('main');
  if (!list || !main) return;
  closeOpDrawer();
  main.appendChild(list);
  document.body.classList.add('list-over');
}
function closeListOver() {
  const list = document.querySelector('.sidebar'), browse = document.getElementById('view-browse');
  document.body.classList.remove('list-over');
  if (list && browse && list.parentElement !== browse) browse.insertBefore(list, browse.firstChild);
}
// A plain click on an instruction in the list over another view opens its page; modified clicks keep the link's own.
// The move is pushed first, as a tab's is, so Back returns to the view the reader left; the instruction takes that entry.
function bindInstructionList() {
  lifecycle.listen(document.getElementById('opcodeList'), 'click', e => {
    const item = e.target.closest?.('a.opcode-item');
    if (!item || !listOverOpen() || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    switchView('browse');
    pushNav();
    selectOp(item.dataset.op, false);
  });
}
function isNarrowViewer() { return typeof matchMedia === 'function' && matchMedia('(max-width: 700px)').matches; }
function opDrawerOpen() {
  const d = document.getElementById('opDrawer');
  return !!(d && !d.hidden);
}
function mountDetailPanel(where) {          // 'drawer' | 'browse'
  const panel = document.getElementById('detailPanel');
  if (!panel) return;
  const host = where === 'drawer' ? document.getElementById('opDrawerBody') : document.getElementById('view-browse');
  const dock = where === 'drawer' ? null : document.getElementById('sassLines');
  if (host && panel.parentElement !== host) host.insertBefore(panel, dock?.parentElement === host ? dock : null);
}
let opDrawerOpener = null;
function openOpDrawer() {
  const d = document.getElementById('opDrawer');
  if (!d) return;
  closeListOver();                      // one surface over a view at a time, as openListOver closes the drawer
  const opening = d.hidden;
  if (opening) opDrawerOpener = document.activeElement;
  mountDetailPanel('drawer');
  d.hidden = false;
  document.body.classList.add('op-drawer-open');
  refreshOpDrawerChrome();
  updateSidebarButton();
  if (opening) document.getElementById('opDrawerClose')?.focus({ preventScroll: true });
}
function closeOpDrawer() {
  const d = document.getElementById('opDrawer');
  if (!d || d.hidden) return;
  const restoreFocus = d.contains(document.activeElement) || document.activeElement === document.body;
  d.hidden = true;
  document.body.classList.remove('op-drawer-open');
  mountDetailPanel('browse');
  updateSidebarButton();
  // The drawer's opcode lives in the hash only while it shows: drop it now so a reload does not reopen it.
  if (document.getElementById('view-' + state.view)?.classList.contains('active')) replaceNav();
  const opener = opDrawerOpener;
  opDrawerOpener = null;
  if (!restoreFocus) return;
  if (opener?.isConnected && opener !== document.body && opener.getClientRects().length) opener.focus({ preventScroll: true });
  else document.getElementById('btnToggleSidebar')?.focus({ preventScroll: true });
}
function refreshOpDrawerChrome() {
  const t = document.getElementById('opDrawerTitle');
  if (t) t.textContent = state.selectedOp || 'instruction';
  const b = document.getElementById('opDrawerBrowse');
  if (b) {
    const parts = [];
    if (state.arch) parts.push('arch:' + encodeURIComponent(state.arch));
    parts.push('view:browse');
    if (state.selectedOp) {
      parts.push(encodeURIComponent(state.selectedOp));
      if (state.selectedVariant)
        parts.push('v:' + encodeURIComponent(state.selectedVariant));
      // Bits nobody set in the lab open the atlas; those built for a line with no word ride nowhere.
      const here = insnHere();
      if (here && here.vk === state.selectedVariant && (here.seed || !here.untouched))
        parts.push(...(here.by === 'the Encoding lab' && !here.seed ? [] : ['f:' + encodeURIComponent(here.vk)]), 'ic:' + here.hex);
    }
    b.setAttribute('href', '#' + parts.join('/'));
  }
}
function openOpHere(opName) {
  if (opLinkTarget(state.view) === 'drawer') openOpDrawer();
  else switchView('browse');
  selectOp(opName);
}
function updateSidebarButton() {
  const btn = document.getElementById('btnToggleSidebar');
  if (!btn) return;
  const on = listOverView(state.view) ? listOverOpen()
    : isNarrowViewer() ? document.body.classList.contains('m-sidebar-open')
    : !document.body.classList.contains('sidebar-hidden');
  btn.setAttribute('aria-pressed', String(on));
  const label = btn.querySelector('.btn-sidebar-label');
  if (label) label.textContent = 'List';
  btn.setAttribute('aria-label', 'Toggle instruction list');
}

function toggleSidebar() {
  if (listOverView(state.view)) {
    if (listOverOpen()) closeListOver();
    else openListOver();
    updateSidebarButton();
    return;
  }
  if (isNarrowViewer()) {
    document.body.classList.toggle('m-sidebar-open');
    updateSidebarButton();
    return;
  }
  const sidebar = document.querySelector('.sidebar');
  const visible = sidebar && getComputedStyle(sidebar).display !== 'none';
  lsSet('sidebarHidden', visible ? 'yes' : 'no');
  applySidebarState();
}

// The tab of the view shown; on the Instruction Atlas page, Encoding Lab or Instruction Atlas by what it shows.
function markTabs() {
  const lab = labTabLit();
  document.querySelectorAll('#viewTabs .tab').forEach(t => {
    const active = t.dataset.view === 'lab' ? lab : t.dataset.view === state.view && !lab;
    // Links and browser history can activate an offscreen tab without focusing it.
    // Wait for the More menu to close and its summary to take the selected label.
    if (active && !t.classList.contains('active')) lifecycle.frame(() => {
      if (!t.classList.contains('active')) return;
      const label = t.closest('#navMore')?.querySelector('summary') || t;
      label.scrollIntoView({block: 'nearest', inline: 'nearest'});
    });
    t.classList.toggle('active', active);
    if (active) t.setAttribute('aria-current', 'page');
    else t.removeAttribute('aria-current');
  });
}

function switchView(name) {
  if (!viewAvailable(name)) { name = bestViewForArch(); }
  const prevView = state.view;
  if (prevView !== name) document.getElementById('viewUnavailable')?.remove();
  if (prevView === 'timing' && name !== prevView) hideTimingLaw(document.getElementById('timingLawHost'));
  state.view = name;
  document.body.dataset.view = name;
  if (prevView !== name) {
    closeOpDrawer();
    closeListOver();
    document.body.classList.remove('m-sidebar-open');
    lifecycle.advance('labOpen');                      // and a lab hand-over in flight (openLabFrom)
    for (const id of ['ptxCoCard', 'ptxTripleCard']) document.getElementById(id)?._close?.();
  }
  if (name === 'browse' || name === 'bits') mountDetailPanel('browse');
  updateSidebarButton();
  markTabs();
  const more = document.getElementById('navMore');
  if (more) {
    more.open = false;
    const selected = more.querySelector('.tab.active');
    more.querySelector('summary').textContent = selected ? selected.childNodes[0].textContent.trim() : 'More';
    more.classList.toggle('active', !!selected);
  }
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + name));
  if (name === 'bits' && state.selectedOp) renderBitmapView();
  if (name === 'ptx') {
    renderPtxCrossRef();
    ensurePtxCorr().then(lifecycle.guard(() => renderPtxCrossRef()));
  }
  if (name === 'search') initCorpusSearch();
  if (name === 'isa') initIsaSearch();
  if (name === 'cutile') renderCutilePage();
  if (name === 'archdiff') initArchDiffPane();
  if (name === 'timing') renderTimingLaw(prevView !== 'timing');
  if (name === 'xray') initXrayView();
  syncDetailMode();
}

// ISA SM Versions pane: arch_diff.html in a lazy same-origin iframe. Its pickers ignore #archSelect on purpose.
function initArchDiffPane() {
  const host = document.getElementById('view-archdiff');
  if (!host) return;
  const cur = state.arch || state.archPrimary || '';
  const params = new URLSearchParams();
  if (cur) params.set('b', cur);
  if (Array.isArray(state.archDiffSel)) params.set('sel', state.archDiffSel.join(','));
  if (state.archDiffTab !== 'matrix') params.set('tab', state.archDiffTab);
  const src = 'arch_diff.html' + (params.size ? `?${params}` : '');
  let f = host.querySelector('.archdiff-frame');
  if (f) {
    if (f.dataset.stateSrc !== src) { f.dataset.stateSrc = src; f.src = src; }
    return;
  }
  f = document.createElement('iframe');
  f.className = 'archdiff-frame';
  f.src = src;
  f.dataset.stateSrc = src;
  f.title = 'ISA SM Versions — cross-architecture instruction-set comparison';
  host.appendChild(f);
}

// The iframe owns its controls; selection changes replace the history entry so the URL stays shareable.
function onArchDiffMessage(event) {
  if (event.origin !== location.origin || event.data?.type !== 'archdiff-state-v1') return;
  const frame = document.querySelector('#view-archdiff .archdiff-frame');
  if (!frame || event.source !== frame.contentWindow) return;
  const sel = Array.isArray(event.data.sel) ? event.data.sel.filter(a => typeof a === 'string' && /^sm_[0-9]+[a-z]?$/.test(a)) : null;
  const tab = ['matrix', 'vocab', 'attest'].includes(event.data.tab) ? event.data.tab : 'matrix';
  state.archDiffSel = sel;
  state.archDiffTab = tab;
  if (state.view === 'archdiff') replaceNav();
}

// The manifest's URL for an arch's correlation artifact; without a manifest, the primary's flat file
// (a guess). null when the arch does not serve it. No /api route serves these files.
function correlationUrl(arch, capability, key, legacyName) {
  return archCapability(capability, arch) ? archAssetUrl(arch, key, legacyName) : null;
}
function withQuery(url, query) { return `${url}${url.includes('?') ? '&' : '?'}${query}`; }
// Cached per arch as the in-flight promise. A miss is not remembered: a later manifest may serve it.
function loadCorrelation(cache, arch, capability, key, legacyName, query = '') {
  let p = cache.get(arch);
  if (!p) {
    p = archManifestFirst.then(lifecycle.guard(() => {
      const url = correlationUrl(arch, capability, key, legacyName), guess = state.archManifestMissing;
      return (url ? fetchJsonOrNull(query ? withQuery(url, query) : url) : Promise.resolve(null)).then(lifecycle.guard(d => {
        if ((!url || (d == null && guess)) && cache.get(arch) === p) cache.delete(arch);
        return d;
      }));
    }));
    cache.set(arch, p);
  }
  return p;
}

function ensurePtxCorr() {
  const arch = state.arch;
  if (!archCapability('ptx', arch)) return Promise.resolve(null);
  if (state.ptxCorr && state.ptxCorrArch === arch)
    return Promise.resolve(state.ptxCorr);
  const p = loadCorrelation(ptxCorrCache, arch, 'ptx', 'ptx_correlation', 'ptx_correlation.json', 'lean=1');
  state.ptxCorrLoading = p;
  return p.then(lifecycle.guard(d => {
    if (state.arch === arch) {
      state.ptxCorr = d;
      state.ptxCorrArch = arch;
      state.ptxCorrLoading = null;
    }
    return d;
  }));
}

// The lean table (?lean=1, marked "$lean") holds each pair example cut to the row its badges read and each
// triple list as its length (server/ptx_lean.py). A PTX key's whole examples are fetched once, when a person
// goes to open one, and take the cut ones' place in the table. A table with no mark already holds them all.
// The mark goes back with the request, and the server refuses it (409) once the table on disk is another one.
const PTX_EXAMPLE_PARTS = ['pair_examples', 'triple_examples'];
const ptxExampleLoads = new WeakMap();       // table -> { ready: Set of PTX keys, loading: Map key -> promise }
function ptxExampleState(corr) {
  let st = ptxExampleLoads.get(corr);
  if (!st) ptxExampleLoads.set(corr, st = { ready: new Set(), loading: new Map() });
  return st;
}
function ptxExamplesReady(ptxKey, corr = state.ptxCorr) {
  // a key with no examples in the table has nothing to fetch
  return !corr || !corr.$lean || !(corr.pair_examples?.[ptxKey] || corr.triple_examples?.[ptxKey])
    || ptxExampleState(corr).ready.has(ptxKey);
}
function ensurePtxExamples(ptxKey) {
  const corr = state.ptxCorr, arch = state.ptxCorrArch;
  if (ptxExamplesReady(ptxKey, corr)) return Promise.resolve(corr);
  const st = ptxExampleState(corr);
  let p = st.loading.get(ptxKey);
  if (!p) {
    const url = correlationUrl(arch, 'ptx', 'ptx_correlation', 'ptx_correlation.json');
    if (!url) return Promise.reject(new Error(`${arch} no longer serves a PTX correlation`));
    const query = `examples=${encodeURIComponent(ptxKey)}&of=${encodeURIComponent(corr.$lean)}`;
    p = fetchJson(withQuery(url, query)).then(lifecycle.guard(whole => {
      // a server that does not know ?examples= (an older release, the flat file) answers with a whole table
      if (!Object.keys(whole).every(part => PTX_EXAMPLE_PARTS.includes(part)))
        throw new Error(`${url} did not send the examples of ${ptxKey}`);
      for (const part of PTX_EXAMPLE_PARTS) if (whole[part] && corr[part]) corr[part][ptxKey] = whole[part];
      st.ready.add(ptxKey);
      return corr;
    }));
    st.loading.set(ptxKey, p);
    // A refusal of the table's mark (409) stays, so a stale page asks once per key and not on every hover.
    p.then(() => st.loading.delete(ptxKey), err => { if (err?.status !== 409) st.loading.delete(ptxKey); });
  }
  return p;
}

function ensureTileir() {
  const arch = state.arch;
  if (!archCapability('cutile', arch)) return Promise.resolve(null);
  if (state.tileir && state.tileirArch === arch) return Promise.resolve(state.tileir);
  // The flat legacy file belongs to the primary only.
  const p = loadCorrelation(tileirCache, arch, 'cutile', 'tileir_correlation', 'tileir_correlation.json');
  state.tileirLoading = p;
  return p.then(lifecycle.guard(d => {
    if (state.arch === arch) {
      state.tileir = d;
      state.tileirArch = arch;
      state.tileirLoading = null;
    }
    return d;
  }));
}

// Address bars accept invalid escapes (#pipe:%ZZ) and decodeURIComponent throws on them, which once broke boot.
function safeDecodeHash(fragment) {
  try { return decodeURIComponent(fragment); }
  catch { return fragment; }
}

let pendingHashIc = null;   // a deep-linked `ic:` waiting for the bit editor to mount
function setPendingHashIc(ic) { pendingHashIc = ic; }
function applyHash() {
  if (!location.hash) return;
  const raw = safeDecodeHash(location.hash.slice(1));
  const parts = raw.split('/');
  let opName = null, viewName = null, icHex = null, variantKey = null, hexB64 = null, archName = null, retiredPipe = false;
  let cutileMode = null, cutileKernel = null, cutileArch = null, cutileLine = null, cutileOpsArch = null;
  let vfName = null, muFlag = false, iqVal = null, xrOracle = false, mcTray = null;
  let archDiffSel = null, archDiffTab = 'matrix';
  let atlasPins = null, atlasOps = null, atlasForm = null, atlasHyp = false, atlasPtx = null, atlasHead = null, searchQ = null;
  const searchParts = { q2: '', dir: '', file: '', all: false, offset: 0 };
  let ptxFocusPart = null, ptxQueryPart = null;
  const timingPartList = [];
  for (const p of parts) {
    if (p.startsWith('view:')) viewName = p.slice(5);
    else if (p.startsWith('iq:')) iqVal = searchQueryFromHash(p.slice(3));
    else if (p.startsWith('ic:')) icHex = p.slice(3);
    else if (p.startsWith('v:')) variantKey = p.slice(2);
    else if (p.startsWith('hex:')) hexB64 = p.slice(4);
    else if (p.startsWith('pipe:')) retiredPipe = true;
    else if (p.startsWith('arch:')) archName = p.slice(5);
    else if (p.startsWith('vf:')) vfName = p.slice(3);
    else if (p.startsWith('mu:')) muFlag = p.slice(3) === '1';
    else if (p.startsWith('mc:')) mcTray = p.slice(3);
    else if (p.startsWith('oracle:')) xrOracle = p.slice(7) === '1';
    else if (p.startsWith('sms:')) archDiffSel = p.slice(4).split(',').filter(Boolean);
    else if (p.startsWith('adtab:')) archDiffTab = p.slice(6);
    else if (p.startsWith('ctm:')) cutileMode = p.slice(4);
    else if (p.startsWith('ctk:')) cutileKernel = p.slice(4);
    else if (p.startsWith('cta:')) cutileArch = p.slice(4);
    else if (p.startsWith('ctl:')) cutileLine = p.slice(4);
    else if (p.startsWith('cto:')) cutileOpsArch = p.slice(4);
    else if (p.startsWith('m:')) atlasPins = p.slice(2).split(',').filter(Boolean);
    else if (p.startsWith('o:')) atlasOps = p.slice(2).split(',').filter(Boolean);
    else if (p.startsWith('f:')) atlasForm = p.slice(2);
    else if (p.startsWith('hyp:')) atlasHyp = p.slice(4) === '1';
    else if (p.startsWith('q:')) searchQ = searchQueryFromHash(p.slice(2));
    else if (p.startsWith('q2:')) searchParts.q2 = searchQueryFromHash(p.slice(3));
    else if (p.startsWith('qd:')) searchParts.dir = searchQueryFromHash(p.slice(3));
    else if (p.startsWith('qf:')) searchParts.file = searchQueryFromHash(p.slice(3));
    else if (p === 'scope:all') searchParts.all = true;
    else if (p.startsWith('qo:')) searchParts.offset = Math.max(0, parseInt(p.slice(3), 10) || 0);
    else if (p.startsWith('p:')) atlasPtx = p.slice(2);
    else if (p.startsWith('h:')) atlasHead = p.slice(2);
    else if (p.startsWith('ptx:')) ptxFocusPart = { side: 'ptx', key: p.slice(4) };
    else if (p.startsWith('sass:')) ptxFocusPart = { side: 'sass', key: p.slice(5) };
    else if (p.startsWith('pq:')) ptxQueryPart = p.slice(3);
    else if (isTimingPart(p)) timingPartList.push(p);
    else opName = p;
  }
  // The pipe catalog is retired: an old pipe: link opens unfiltered and the part leaves the address.
  if (retiredPipe) {
    history.replaceState(null, '', '#' + location.hash.slice(1).split('/').filter(p => !p.startsWith('pipe:')).join('/'));
  }
  state.modcomboTray = mcTray ? modcomboNormalize(mcTray) : [];
  if (cutileMode === 'source' || cutileMode === 'ops') state.cutileMode = cutileMode;
  if (cutileKernel) state.cutileKernel = cutileKernel;
  if (cutileArch) state.cutileArch = cutileArch;
  if (cutileLine != null && Number.isFinite(Number(cutileLine))) state.cutileLine = Number(cutileLine);
  if (cutileOpsArch) state.cutileOpsArch = cutileOpsArch;
  if (viewName === 'archdiff') {
    state.archDiffSel = archDiffSel;
    state.archDiffTab = ['matrix', 'vocab', 'attest'].includes(archDiffTab) ? archDiffTab : 'matrix';
  }
  // switchArch is async and rewrites the hash: capture the fragment, switch, restore it, re-run.
  const curArch = state.arch || state.archPrimary;
  const wantArch = archName || state.archPrimary;
  if (wantArch && wantArch !== curArch) {
    if (!state.archList.some(a => a.arch === wantArch)) {
      if (state.archManifestMissing) {
        // No manifest yet means unknown is loading: the archs poller re-applies this unless the reader moved on.
        state.pendingArchHash = { arch: wantArch, hash: location.hash };
        return;                         // do not apply a sibling's op/view to the primary
      }
      // Never apply another SM's opcode, search or instruction bits here.
      if (state.view === 'search' && !document.querySelector('#view-search.active')) switchView(state.view);
      const sm = /^sm_0*([1-9][0-9]*)[af]?$/i.exec(wantArch)?.[1];
      const why = state.cudaOnly?.[sm] || 'This architecture is unavailable in this viewer.';
      history.replaceState(null, '', currentNavHash());
      archSwitchFailedNotice(wantArch, why, false);
      return;
    } else {
      const pending = location.hash;
      switchArch(wantArch).then(lifecycle.guard(() => {
        if (state.arch !== wantArch) return;   // superseded by a user switch
        history.replaceState(null, '', pending);
        reapplyHash();
      })).catch(lifecycle.guard(e => {
        // The URL must never claim an SM the page is not showing (a 503 once left an sm_89 link rendering sm_103a).
        console.warn('arch deep-link switch failed:', e);
        // A direct Search link defers its first paint until the SM switch.
        if (state.view === 'search' && !document.querySelector('#view-search.active')) switchView(state.view);
        archSwitchFailedNotice(wantArch, e);
      }));
      return;
    }
  }
  if (state.schemaDeferred && (opName || variantKey || (viewName && viewName !== 'search'))) {
    withSchema(reapplyHash);
    return;
  }
  // A 'this' link on an arch without its own attestation degrades to 'all'.
  let wantVf = (vfName === 'any' || vfName === 'this') ? vfName : 'all';
  if (wantVf !== 'all' && !attestAvailable()) wantVf = 'all';
  if (wantVf === 'this' && attestArchIndex(state.arch || state.archPrimary) < 0)
    wantVf = 'all';
  if (wantVf !== state.variantAttestFilter || muFlag !== state.hideUnusedMods) {
    state.variantAttestFilter = wantVf;
    state.hideUnusedMods = muFlag;
    if (!opName && state.selectedOp && document.getElementById('detailInner'))
      renderDetail();
  }
  if (hexB64) {
    try {
      const b = hexB64.replace(/-/g, '+').replace(/_/g, '/');
      const pad = b.length % 4 ? '='.repeat(4 - (b.length % 4)) : '';
      const text = decodeURIComponent(escape(atob(b + pad)));
      const inp = document.getElementById('disInput');
      if (inp) {
        inp.value = text;
        lsSet('sass_isa.disInput', text);
      }
      // A viewer without Decode only keeps the words in the box (the link's notice says why).
      if (viewAvailable('disasm')) lifecycle.timeout(() => {
        if (typeof runHexDecoder === 'function') runHexDecoder();
      }, 0);
    } catch (e) { console.warn('Failed to decode hex hash:', e); }
  }
  // An opcode without an explicit view switches to Browse, else a link from another tab strands the reader
  // with no detail panel.
  if (iqVal != null) state.isaQuery = iqVal;
  else if (viewName === 'isa') state.isaQuery = '';
  if (viewName === 'ptx') {
    state.ptxFocus = ptxFocusPart && ptxFocusPart.key ? ptxFocusPart : null;
    state.ptxSearchText = ptxQueryPart || '';
  }
  if (viewName === 'timing') state.timing = timingParseParts(timingPartList);
  let effectiveView = viewName;
  if (!effectiveView && opName) {
    // An op-only link stays on browse/bits; from any other view the drawer opens over it.
    if (opLinkTarget(state.view) !== 'drawer') { effectiveView = state.view === 'bits' ? 'bits' : 'browse'; }
  }
  if (effectiveView) {
    const requestedView = effectiveView;
    if (!viewAvailable(effectiveView)) effectiveView = state.referenceOnly && opName ? 'browse' : bestViewForArch();
    // switchView runs the per-view init and never pushes history.
    switchView(effectiveView);
    if (requestedView !== effectiveView) {
      history.replaceState(null, '', currentNavHash());
      viewUnavailableNotice(requestedView, effectiveView);
    }
  }
  if (state.view === 'isa') {
    const isaInput = document.getElementById('isaSearch');
    if (isaInput && isaInput.value !== (state.isaQuery || '')) {
      isaInput.value = state.isaQuery || '';
      doIsaSearch();
    }
  }
  // A search hash names the whole search, so a link runs exactly that search; without q: it is the page
  // before a search. An op link that only opens the drawer leaves it alone.
  if (state.view === 'search' && (searchQ != null || viewName === 'search'))
    applySearchHashQuery({ q: searchQ, ...searchParts });
  // Park the ic before the renders: the editor consumes it at mount, so the async witness seed cannot win.
  try { pendingHashIc = icHex && state.view !== 'xray' ? BigInt.asUintN(128, BigInt('0x' + icHex)) : null; } catch { pendingHashIc = null; }
  // The drawer follows the hash, so clicks, Back, Forward and reloads reconstruct the same way.
  const opInList = !!(opName && state.opList.find(o => o.name === opName));
  const wantDrawer = opInList && opLinkTarget(state.view) === 'drawer';
  if (wantDrawer) openOpDrawer();
  // Every hash carries v:, so v: names the atlas's form only when it is not the default.
  let atlasFormPart = atlasForm;
  if (!atlasFormPart && opInList && variantKey) {
    const op = state.opList.find(o => o.name === opName);
    const vk = viewerVk(variantKey);
    if (op && vk !== defaultVariantKey(op)) atlasFormPart = vk;
  }
  state.atlasRoute = opInList ? { op: opName, arch: state.arch || state.archPrimary,
    pins: atlasPins || [], ops: atlasOps || [], form: atlasFormPart, ptx: atlasPtx || null, head: atlasHead, hyp: atlasHyp } : null;
  // An f: beside the ic: is the atlas's own address (atlasHashParts), whose bits the atlas lands.
  state.labOverride = opInList && icHex && !atlasForm && state.view !== 'xray' ? opName : null;
  // An ic: without f: is an Encoding Lab address: say so where the lab is off, rather than drop the bits silently.
  if (state.labOverride && !viewAvailable('lab')) viewUnavailableNotice('lab', state.view);
  if (opInList) setInsn(pendingHashIc !== null && atlasForm ? { ...labInsn(pendingHashIc), op: opName, vk: viewerVk(atlasForm), by: 'the address' } : null);
  if (opInList) {
    selectOp(opName);
  } else if (!opName && opDrawerOpen()) { closeOpDrawer(); }
  else if (!opName && state.view === 'browse' && state.selectedOp) {
    state.selectedOp = null;
    renderSidebar();
    clearDetailPanel();
  }
  if (variantKey) {
    // A deep link may name a folded SYNTH twin or a _merged_variants tombstone.
    state.selectedVariant = viewerVk(variantKey);
    renderDetail();
  }
  if (state.view === 'bits' && state.selectedOp) { renderBitmapView(); }
  if (atlasShown() || document.getElementById('detailBitlayout')?._bitLayoutState) pendingHashIc = null;
  // An absent ic on an X-ray fragment is the empty state: Back must clear the panels.
  if (state.view === 'xray') {
    if (xrOracle) xrayState.oracle = true;  // deep link opted into the oracle
    if (icHex) xrayApplyHashIc(icHex);
    // An op link that opened the drawer over X-ray must not wipe the explained encoding behind it.
    else if (!wantDrawer) xrayClear();
  }
  // Complete the address now, or a reload right after reads the bare op link and lands on Browse.
  if (wantDrawer && !viewName) history.replaceState(null, '', currentNavHash());
}

// The lab's bits become the reader's; replaceState so bit flips do not flood the history.
function persistIcToHash(icBigInt) {
  if (!labShown() || document.getElementById('detailBitlayout')?._bitLayoutState?.ic !== icBigInt) return;
  if (!state.selectedOp || !state.selectedVariant) return;
  setInsn(labInsn(icBigInt));
  // X-ray owns its hash shape, and only the lab reads ic: back.
  if (state.view === 'xray') return;
  const h = currentNavHash();
  if (location.hash !== h) history.replaceState(null, '', h);
}
function setInsn(rec) {
  state.insn = rec;
  if (opDrawerOpen()) refreshOpDrawerChrome();
}
function labShown() {
  return !state.referenceOnly && (opDrawerOpen() || (state.view === 'browse' && detailMode() === 'lab'));
}
// The lab's bits as the page's instruction; `by` names who set them where the atlas shows them. `seed`: the variant's own,
// which the lab finds again by itself; `untouched`: no reader set them, so they ride no address.
function labInsn(icBigInt, seed = false) {
  // All 32 hex digits: X-ray's grammar counts them.
  return { arch: state.arch || state.archPrimary, op: state.selectedOp, vk: state.selectedVariant,
    hex: icBigInt.toString(16).padStart(32, '0'), seed, untouched: seed, by: 'the Encoding lab' };
}
// The page's instruction while it is this SM's and opcode's.
function insnHere() {
  const p = state.insn;
  return p && p.arch === (state.arch || state.archPrimary) && p.op === state.selectedOp ? p : null;
}
// Its bits on this variant, unless they are the lab's own seed.
function insnBits() {
  const p = insnHere();
  return p && !p.seed && p.vk === state.selectedVariant ? BigInt('0x' + p.hex) : null;
}
// The bits the lab opens on: a link's, else the page's instruction's; null for its own seed.
function labPin() {
  return pendingHashIc !== null ? pendingHashIc : insnBits();
}
// Only while the lab shows them.
function labHashIc() {
  return state.view !== 'xray' && labShown() && insnBits() !== null && !insnHere().untouched ? insnHere().hex : null;
}
// The drawer over Corpus search keeps the search under it in the address.
function searchUnderDrawerParts() {
  return state.view === 'search' ? ['view:search', ...corpusSearchHashParts()] : [];
}
// They ride the lab's hashes too. A route a link brought and the atlas has not shown yet comes first;
// the form rides only while the atlas shows (otherwise the lab's v: names it).
function atlasHashParts() {
  const r = state.atlasRoute, out = [];
  const a = r && r.op === state.selectedOp ? r : state.atlasParts;
  if (!a || a.op !== state.selectedOp || a.arch !== (state.arch || state.archPrimary)) return out;
  if (a.pins.length) out.push('m:' + a.pins.map(encodeURIComponent).join(','));
  if (a.ops.length) out.push('o:' + a.ops.map(encodeURIComponent).join(','));
  // Bits ride beside a form: those the atlas has still to land (the lab's, an address's), else its own word. An ic:
  // without one is the lab's.
  const here = atlasShown() ? insnHere() : null, held = here && here.by && !here.untouched ? here : null;
  const form = !atlasShown() ? null : held ? held.vk : (a.ic && a.formVk) || a.form, ic = held ? held.hex : a.ic;
  if (form) out.push('f:' + encodeURIComponent(form));
  // p: a PTX pin ('~' = by shared lines); h: a head's modifiers
  if (a.ptx) out.push('p:' + encodeURIComponent(a.ptx));
  else if (a.head != null) out.push('h:' + encodeURIComponent(a.head));
  if (a.hyp) out.push('hyp:1');             // hypotheses on: a route to a declared combination opens on it
  if (form && ic) out.push('ic:' + ic);
  return out;
}

// Major navigations push a history entry; fine-grained changes replace it. pushState/replaceState fire no
// hashchange, so popstate is the only foreign navigation.

function currentNavHash() {
  const parts = [];
  if (state.arch)
    parts.push('arch:' + encodeURIComponent(state.arch));
  // A closed drawer leaves the opcode out, or Back, Forward and reload would open a drawer the reader never opened.
  if (state.selectedOp && (opLinkTarget(state.view) === 'inline' || opDrawerOpen())) {
    parts.push(encodeURIComponent(state.selectedOp));
    if (state.selectedVariant) parts.push('v:' + encodeURIComponent(state.selectedVariant));
    parts.push(...atlasHashParts());
    // Every write rebuilds the hash from here, so a part not written here is dropped by the next write.
    const ic = labHashIc();
    if (ic) parts.push('ic:' + ic);
  }
  if (state.view) parts.push('view:' + state.view);
  if (state.view === 'search') parts.push(...corpusSearchHashParts());
  if (state.view === 'ptx') parts.push(...ptxHashParts(state.ptxFocus, state.ptxSearchText));
  if (state.view === 'timing') parts.push(...timingHashParts(state.timing));
  // An ic a hash asked for rides until its explain lands, so a reload meanwhile keeps it.
  const xrayHex = xrayState.asked || xrayState.hex;
  if (state.view === 'xray' && xrayHex) {
    parts.push('ic:' + xrayHex);
    if (xrayState.oracle) parts.push('oracle:1');
  }
  if (state.variantAttestFilter && state.variantAttestFilter !== 'all')
    parts.push('vf:' + state.variantAttestFilter);
  if (state.hideUnusedMods) parts.push('mu:1');
  const tray = modcomboTray();
  if (tray.length) parts.push('mc:' + tray.join('.'));
  if (state.view === 'archdiff') {
    if (Array.isArray(state.archDiffSel))
      parts.push('sms:' + state.archDiffSel.map(encodeURIComponent).join(','));
    if (state.archDiffTab !== 'matrix')
      parts.push('adtab:' + state.archDiffTab);
  }
  if (state.view === 'cutile') {
    parts.push('ctm:' + (state.cutileMode === 'ops' ? 'ops' : 'source'));
    if (state.cutileMode === 'ops') {
      if (state.cutileOpsArch) parts.push('cto:' + encodeURIComponent(state.cutileOpsArch));
    } else {
      if (state.cutileKernel) parts.push('ctk:' + encodeURIComponent(state.cutileKernel));
      if (state.cutileArch) parts.push('cta:' + encodeURIComponent(state.cutileArch));
      if (Number.isFinite(Number(state.cutileLine))) parts.push('ctl:' + Number(state.cutileLine));
    }
  }
  // ISA search's query rides from state on its own page, written like searchHashPart so a '/' cannot split it.
  if (state.view === 'isa' && state.isaQuery) parts.push(searchHashPart(state.isaQuery, 'iq'));
  const raw = location.hash ? safeDecodeHash(location.hash.slice(1)) : '';
  for (const p of raw.split('/')) {
    if (p.startsWith('hex:')) parts.push(p);
    else if (p.startsWith('iq:') && state.view !== 'isa') parts.push(searchHashPart(searchQueryFromHash(p.slice(3)), 'iq'));
  }
  return '#' + parts.join('/');
}

// Nav links are real <a href> deep links: a middle-click new tab loads straight from the href, so they pin
// arch:<sm>. Part order mirrors currentNavHash/applyHash.
function buildOpHash(op, vkey = null) {
  const parts = [];
  if (state.arch) parts.push('arch:' + encodeURIComponent(state.arch));
  parts.push(encodeURIComponent(op));
  if (vkey) parts.push('v:' + encodeURIComponent(vkey));
  return '#' + parts.join('/');
}
function buildViewHash(view) {
  const parts = [];
  if (state.arch) parts.push('arch:' + encodeURIComponent(state.arch));
  parts.push('view:' + view);
  return '#' + parts.join('/');
}
// applyHash decodes before it splits on '/', and no PTX or SASS name holds one.
function ptxHashParts(focus, q) {
  const out = [];
  if (focus && focus.key) out.push((focus.side === 'sass' ? 'sass:' : 'ptx:') + encodeURIComponent(focus.key));
  const text = String(q || '').replace(/\//g, ' ');
  if (text.trim()) out.push('pq:' + encodeURIComponent(text));
  return out;
}
function buildPtxHash(side, key, q) {
  const parts = [];
  if (state.arch) parts.push('arch:' + encodeURIComponent(state.arch));
  parts.push('view:ptx', ...ptxHashParts(key ? { side, key } : null, q));
  return '#' + parts.join('/');
}
// h: holds the head's modifiers. view:browse, since an op link from another view opens the drawer's lab.
function buildAtlasHeadHash(head) {
  const s = String(head || ''), i = s.indexOf('.');
  const parts = [];
  if (state.arch) parts.push('arch:' + encodeURIComponent(state.arch));
  parts.push(encodeURIComponent(i < 0 ? s : s.slice(0, i)), 'h:' + encodeURIComponent(i < 0 ? '' : s.slice(i + 1)), 'view:browse');
  return '#' + parts.join('/');
}
function buildAtlasPtxHash(op, ptx) {
  const parts = [];
  if (state.arch) parts.push('arch:' + encodeURIComponent(state.arch));
  parts.push(encodeURIComponent(op), 'p:' + encodeURIComponent(ptx), 'view:browse');
  return '#' + parts.join('/');
}
function buildAtlasOpHash(op) {
  const parts = [];
  if (state.arch) parts.push('arch:' + encodeURIComponent(state.arch));
  parts.push(encodeURIComponent(op), 'view:browse');
  return '#' + parts.join('/');
}
// So a link lands where atlas.js's bridgeRoute will: the document once here, else a promise of it.
// A failed fetch is remembered as none.
const ptxAtlasDocs = new Map();
function ptxAtlasDoc(op) {
  const k = `${state.arch}/${op}`;
  if (ptxAtlasDocs.has(k)) return ptxAtlasDocs.get(k);
  const p = lifecycle.fetch(`/api/atlas?arch=${encodeURIComponent(state.arch)}&op=${encodeURIComponent(op)}`, { headers: { Accept: 'application/json' } })
    .then(lifecycle.guard(r => (r.ok ? r.json() : null))).catch(lifecycle.guard(() => null))
    .then(lifecycle.guard(d => { const doc = d && Array.isArray(d.combos) ? d : null; ptxAtlasDocs.set(k, doc); return doc; }));
  ptxAtlasDocs.set(k, p);
  if (ptxAtlasDocs.size > 80) ptxAtlasDocs.delete(ptxAtlasDocs.keys().next().value);
  return p;
}
// Each head's links, from the server's bridge; a failed fetch is remembered as none.
const ptxAtlasBridges = new Map();
function ptxAtlasBridge() {
  const arch = state.arch;
  if (ptxAtlasBridges.has(arch)) return ptxAtlasBridges.get(arch);
  const p = lifecycle.fetch(`/api/atlas_bridge?arch=${encodeURIComponent(arch)}`, { headers: { Accept: 'application/json' } })
    .then(lifecycle.guard(r => (r.ok ? r.json() : null))).catch(lifecycle.guard(() => null))
    .then(lifecycle.guard(d => { const heads = (d && d.heads) || null; ptxAtlasBridges.set(arch, heads); return heads; }));
  ptxAtlasBridges.set(arch, p);
  return p;
}
function ptxAtlasRoute(doc, st) {
  const dc = doc && doc.declared;
  const decl = ((dc && dc.combos) || []).map(c => ({ vals: c.vals, mods: (c.vals || []).filter(Boolean).join('.') }));
  return atlasPure.bridgeRoute(doc, decl, st, !!(dc && dc.listed !== false));
}
function followNavHash(href) {
  history.pushState(null, '', href);
  reapplyHash();
}
// `hash` includes the '#'; attr values are escaped, innerHTML is the caller's.
// No `opts = {}` default: the test extractor brace-matches from the first '{'.
function makeNavLink(hash, innerHTML, opts) {
  opts = opts || {};
  const cls = opts.cls ? ` class="${opts.cls}"` : '';
  const attrs = Object.entries(opts.attrs || {}).map(([k, v]) => ` ${k}="${escapeHtml(String(v))}"`).join('');
  return `<a href="${hash}"${cls}${attrs}>${innerHTML}</a>`;
}

let _applyingNavHash = false;
function pushNav()   { _writeNav(true); }
function replaceNav(){ _writeNav(false); }
function _writeNav(push) {
  if (!lifecycle.alive || _applyingNavHash) return;
  const h = currentNavHash();
  if (h === location.hash) {
    if (!push) return;
    return;
  }
  if (push) history.pushState(null, '', h);
  else history.replaceState(null, '', h);
}

function reapplyHash() {
  _applyingNavHash = true;
  try { applyHash(); }
  finally { _applyingNavHash = false; }
}

// A fragment navigation fires popstate and then hashchange for the same URL. popstate applies it; the
// hashchange must not apply the completed address again (a second navigation re-ran the view's init and
// stole the drawer's focus). _poppedUrl lives until the next hashchange.
let _poppedUrl = null;

// A fragment always wins over a parked KernelScope arch hint.
function dropArchHint() { if (state.pendingArchHash?.hint) state.pendingArchHash = null; }

function onPopState() {
  _poppedUrl = null;
  dropArchHint();
  // Full-screen open: its sentinel was just popped, so Back only closes it.
  if (vizFsState && vizFsState.open) {
    exitVizFullscreen('popstate');
    return;
  }
  const url = location.href;
  reapplyHash();
  _poppedUrl = url;
}

// The browser did not consume the modal sentinel: close full-screen without history.back(), then rebuild,
// unless this is the tail of the navigation popstate just applied.
function onHashChange(e) {
  dropArchHint();
  const popped = _poppedUrl;
  _poppedUrl = null;
  if (popped && e?.newURL === popped) return;
  if (vizFsState && vizFsState.open) exitVizFullscreen('hashchange');
  reapplyHash();
}

// Plain href="#OP" links must not drop the architecture.
function bindArchPinnedLinks() {
  lifecycle.listen(document, 'click', e => {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const a = e.target.closest?.('a[href^="#"]');
    if (!a) return;
    const href = a.getAttribute('href') || '';
    const tail = href.slice(1);
    if (!tail || tail.split('/').some(p => p.startsWith('arch:')) || !state.arch) return;
    e.preventDefault();
    const hash = `#arch:${encodeURIComponent(state.arch)}/${tail}`;
    history.pushState(null, '', hash);
    reapplyHash();
  });
}

// A hung response never rejects, hence the hard timeout. `priority` only orders the queue: an origin allows
// 6 connections and tiny live decode POSTs must not queue behind cold panel work.
async function fetchJson(path, timeoutMs = FETCH_TIMEOUT_MS, priority = 'auto') {
  const sep = path.includes('?') ? '&' : '?';
  const r = await lifecycle.fetch(`${path}${sep}v=${DATA_VER}`,
                        { signal: AbortSignal.timeout(timeoutMs), priority });
  if (!lifecycle.alive) return;
  if (!r.ok) throw Object.assign(new Error(`Failed to fetch ${path}: ${r.status}`), { status: r.status });
  return r.json();
}
async function fetchJsonRetry(path, timeoutMs, attempts = 3) {
  let lastError;
  for (let attempt = 1; attempt <= attempts; attempt++) {
    try {
      return await fetchJson(path, timeoutMs);
    } catch (err) {
  if (!lifecycle.alive) return;
      lastError = err;
      if (attempt < attempts)
        await new Promise(resolve => lifecycle.timeout(resolve, 400 * attempt));
  if (!lifecycle.alive) return;
    }
  }
  throw lastError;
}
// A schema is asked for packed (?pack=1: its value tables as runs, a small fraction of the bytes) and
// unpacked here into the document the plain address sends (schema_pack.js).
async function fetchPackedSchema(path, timeoutMs, attempts = 3) {
  return unpackSchema(await fetchJsonRetry(withQuery(path, 'pack=1'), timeoutMs, attempts));
}
// The primary's schema for the boot. index.html started that request with the page (window.__viewerSchema);
// one boot adopts its answer, and a failed one (null) is asked for anew, with the tries a boot always had.
async function fetchBootSchema(timeoutMs, attempts = 3) {
  const early = window.__viewerSchema;
  window.__viewerSchema = null;
  const packed = early && typeof early.then === 'function' ? await Promise.resolve(early).catch(() => null) : null;
  return packed ? unpackSchema(packed) : fetchPackedSchema('schema.json', timeoutMs, attempts);
}
async function fetchJsonOrNull(path, priority = 'auto') {
  try { return await fetchJson(path, FETCH_TIMEOUT_MS, priority); }
  catch {
  if (!lifecycle.alive) return; return null; }
}
// fetchJsonOrNull for a cache: null only when the data is absent (a 404, or a body that is not JSON).
// Any other failure, such as a 503 at the server's memory limit, another 5xx, a timeout or a dropped
// connection, says nothing about the data, so it rejects and the cache asks again on the next use.
async function fetchJsonOrAbsent(path, priority = 'auto') {
  try { return await fetchJson(path, FETCH_TIMEOUT_MS, priority); }
  catch (err) {
  if (!lifecycle.alive) return;
    if (err?.status === 404 || err instanceof SyntaxError) return null;
    throw err;
  }
}
// `pending` kept in `cache` under `key`, unless it rejects: then the entry goes and this caller gets
// `failed`, so a request that failed is made again on the next use rather than read as "absent".
function cacheUnlessFailed(cache, key, pending, failed = null) {
  const p = pending.catch(lifecycle.guard(() => {
    if (cache.get(key) === p) cache.delete(key);
    return failed;
  }));
  cache.set(key, p);
  return p;
}
// Same hard timeout as fetchJson: a hung decode must reject into its pill, never freeze.
function postJson(path, body, timeoutMs = 10000, priority = 'auto', owner = lifecycle) {
  return owner.fetch(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
    priority,
  }).then(owner.guard(r => r.json()));
}
// POST /api/assemble_lines (the SASS Checker): {ok, status, j}, never a throw, so the panel can say what
// went wrong in the server's words; a reply that is not JSON gives j null.
async function postAssembleLines(body, timeoutMs = 30000) {
  try {
    const r = await lifecycle.fetch('/api/assemble_lines', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body), signal: AbortSignal.timeout(timeoutMs) });
    const j = await r.json().catch(() => null);
    return { ok: r.ok && !!(j && j.ok), status: r.status, j };
  } catch (e) {
    return { ok: false, status: 0, j: { error: e && e.name === 'TimeoutError' ? 'The assembler did not answer in time.'
      : `The assembler could not be reached (${e && e.message}).` } };
  }
}
const decodeRequests = decoderRequests(postJson);
// A reply other than a 404 that is not OK (a 503 at the server's memory limit, another 5xx), a
// timeout or a dropped connection is not kept, so the next use asks again; the caller still gets
// what such a reply said, when it accepts it, so an error can show the server's own words.
function memoJson(cache, key, url, accept, priority = 'auto') {
  let p = cache.get(key);
  if (p) return p;
  let failed = true;                       // until a reply says otherwise
  p = lifecycle.fetch(url, { priority, signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) })
    .then(lifecycle.guard(r => {
      const retryable = !r.ok && r.status !== 404;
      return r.json().catch(err => {
        if (!(err instanceof SyntaxError)) throw err;
        return null;                     // a 404's body may be a page: absent
      }).then(d => { failed = retryable; return d; });
    }))
    .then(lifecycle.guard(d => d != null && accept(d) ? d : null))
    .catch(lifecycle.guard(() => null))
    .finally(() => { if (failed && cache.get(key) === p) cache.delete(key); });
  cache.set(key, p);
  return p;
}
async function copyWithFlash(el, text, { ms = 600, label = true } = {}) {
  const request = el._copyRequest = {};
  lifecycle.cancelTimeout(el._copyTimer);
  if (el._copyLabel != null && el.textContent === 'copied!') el.textContent = el._copyLabel;
  delete el._copyLabel; el.classList.remove('copied');
  if (el.nextElementSibling?.classList.contains('copy-status')) el.nextElementSibling.remove();
  try {
    await navigator.clipboard.writeText(text);
  if (!lifecycle.alive) return;
  } catch {
  if (!lifecycle.alive) return;
    if (el._copyRequest !== request || !el.isConnected) return;
    const note = document.createElement('span');
    note.className = 'copy-status'; note.setAttribute('role', 'status');
    el.after(note);
    lifecycle.frame(() => { note.textContent = 'Copy failed — select and copy the text.'; });
    lifecycle.timeout(() => note.remove(), 3000);
    return;
  }
  if (el._copyRequest !== request || !el.isConnected) return;
  const original = el._copyLabel ?? el.textContent;
  el._copyLabel = original;
  el.classList.add('copied');
  if (label) el.textContent = 'copied!';
  el._copyTimer = lifecycle.timeout(() => {
    if (label && el.textContent === 'copied!') el.textContent = original;
    el.classList.remove('copied'); delete el._copyLabel;
  }, ms);
}

export { _applyingNavHash, applySidebarState, bindArchPinnedLinks, bindInstructionList, buildAtlasHeadHash, buildAtlasOpHash,
  buildAtlasPtxHash, buildOpHash, buildPtxHash, buildViewHash, closeListOver, closeOpDrawer, copyWithFlash, currentNavHash,
  cacheUnlessFailed, decodeRequests, ensurePtxCorr, ensurePtxExamples, ensureTileir, fetchBootSchema, fetchJson,
  fetchJsonOrAbsent, fetchJsonOrNull, fetchPackedSchema, followNavHash, ptxExamplesReady,
  insnBits, insnHere, labInsn, labPin, labShown, makeNavLink, markTabs, memoJson, onArchDiffMessage, onHashChange, onPopState,
  listOverOpen, opDrawerOpen, opLinkTarget, openOpDrawer, openOpHere, persistIcToHash, postAssembleLines, postJson, ptxAtlasBridge, ptxAtlasDoc,
  ptxAtlasRoute, pushNav, reapplyHash, refreshOpDrawerChrome, replaceNav,
  safeDecodeHash, searchUnderDrawerParts, setInsn, setPendingHashIc, switchView, toggleSidebar,
  updateSidebarButton };
