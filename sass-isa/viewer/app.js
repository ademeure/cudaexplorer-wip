import { Lifetime } from './lifecycle.mjs';
import { hideTimingLaw } from './timing_law.js?v=timing_law_v1';
import { applyKernelScopeArchHint, archCapability, bindViewerLifetime, earlyArchs, hydrateBootEvidence, lifecycle, lsGet, schemaCache,
  setArchManifestFirst, state, viewAvailable } from './app/core.js';
import { applySidebarState, bindArchPinnedLinks, bindInstructionList, closeListOver, closeOpDrawer, fetchBootSchema,
  listOverOpen, onArchDiffMessage, onHashChange, onPopState, opDrawerOpen, reapplyHash, replaceNav,
  safeDecodeHash, switchView, toggleSidebar, updateSidebarButton } from './app/nav.js';
import { showCutilePairExamples } from './app/cutile.js';
import { bindSearch, bindTabs, fetchArchSchema, indexSchema, initArchSwitcher, installArchManifest, pollArchs,
  pollArchsHandOff, refreshArchUi, renderCategoryChips, renderEmptyState, renderHeaderStats, renderSidebar,
  updateArchBanner, withSchema } from './app/arch.js';
import { atlasCtl, clearDetailPanel } from './app/detail.js';
import { sizeRowWindow } from './app/evidence.js';
import { bindGlobalSassSearch } from './app/corpus.js';
import { bindPtxSearch, closePairExamples, exitVizFullscreen, initVizFullscreen, ptxMapCtl, showPairExamples } from './app/ptx.js';
import { witnessChannelNotice } from './app/fields.js';
import { bindHexDecoder, buildSiblingSeenIndex } from './app/decode.js';
import { bindXrayButtons, renderCoverage } from './app/xray.js';
import { bindSassLines } from './app/asmpanel.js';

function bootFailureBanner(err) {
  const div = document.createElement('div');
  div.id = 'bootFailure';
  div.setAttribute('role', 'alert');
  div.textContent = `${state.schema ? 'ISA evidence' : 'Viewer'} could not load: ${err && err.message || err}. `;
  const a = document.createElement('a');
  a.textContent = 'Retry';
  a.href = '';
  div.appendChild(a);
  document.body.appendChild(div);
}

async function boot() {
  try {
    {
      const sel = document.getElementById('archSelect');
      const m = /(?:^#|\/)arch:(sm_[0-9]+[a-z]?)\b/.exec(
        safeDecodeHash(location.hash || ''));
      if (sel) {
        const label = m ? m[1].replace(/^sm_/, 'SM ') : 'SM …';
        const opt = document.createElement('option');
        opt.textContent = label;
        sel.replaceChildren(opt);
      }
      // Without this the page sits silent while a busy server takes seconds to answer.
      const note = document.createElement('div');
      note.id = 'bootLoadingNote';
      note.textContent = 'loading ISA data…';
      document.body.appendChild(note);
    }
    // A normal visit can paint the primary map before the manifest arrives.
    // A deep link needs only the requested SM, and Corpus Search uses just
    // its manifest counts and the search API until a reader opens a tool.
    const archsPending = earlyArchs();
    const parts = safeDecodeHash(location.hash.slice(1)).split('/');
    const requested = parts.find(p => p.startsWith('arch:'))?.slice(5);
    if (requested || parts.includes('view:search')) {
      const first = await archsPending;
      if (!lifecycle.alive) return;
      if (first?.current && first.archs?.length) {
        state.archPrimary = first.current;
        state.archList = first.archs;
        state.arch = requested && archCapability('schema', requested) ? requested : first.current;
        const saved = lsGet('viewer.sassLines.open') === '1' && (!first.reference_only || first.local_assembly);
        state.schemaDeferred = (!requested || requested === state.arch)
          && parts.includes('view:search') && !saved && viewAvailable('search')
          && !parts.some(p => p && !p.includes(':')); // An opcode opens its drawer immediately.
      }
    }
    const schema = state.schemaDeferred ? null : state.arch && state.arch !== state.archPrimary
      ? await fetchArchSchema(state.arch) : await fetchBootSchema(45000, 3);
    if (!lifecycle.alive) return;
    state.schema = schema;
    state.archPrimary ||= String(schema?.arch || (await archsPending)?.current || '').trim().toLowerCase();
    if (!lifecycle.alive) return;
    if (!/^sm_[0-9]+[a-z]?$/.test(state.archPrimary))
      throw new Error('Viewer schema/server did not declare a valid primary architecture');
    state.arch ||= state.archPrimary;
    if (schema?.arch && schema.arch !== state.arch)
      throw new Error('The schema and requested architecture disagree. Reload this viewer.');
    state.archManifestMissing = true;
    state.witnessDefaultsStatus = 'loading';
    state.siblingSeen = schema ? buildSiblingSeenIndex(schema) : new Map();
    if (schema) schemaCache.set(state.arch, schema);
    const manifest = archsPending.then(lifecycle.guard(resp => {
      if (resp) {
        if (resp.current && String(resp.current).toLowerCase() !== state.archPrimary)
          throw new Error('Schema and server primary architecture disagree; reload this viewer');
        const wasWarming = state.corpusWarming;
        installArchManifest(resp);
        refreshArchUi(wasWarming);
        pollArchsHandOff();
      } else {
        state.archManifestFailed = true;
        updateArchBanner();
        pollArchs('loading');
      }
    }));
    setArchManifestFirst(manifest.catch(lifecycle.guard(() => {})));
    state.evidenceLoading = !state.schemaDeferred;
    const hydration = state.schemaDeferred ? null : hydrateBootEvidence(state.arch, schema, manifest);
    initArchSwitcher();
    window._viewer = { state, showPairExamples: lifecycle.guard(showPairExamples), showCutilePairExamples: lifecycle.guard(showCutilePairExamples), indexSchema: lifecycle.guard(indexSchema) };
    // A shared link or saved editor can ask for native tools. Check what this
    // server supports before opening either, even when its schema arrives first.
    // A fresh visit to the map can still paint immediately.
    let directTab = false;
    if (location.hash || lsGet('detailMode') === 'lab' || lsGet('viewer.sassLines.open') === '1') {
      await manifest;
      if (!lifecycle.alive) return;
      const route = safeDecodeHash(location.hash.slice(1)).split('/');
      const tab = route.find(p => p.startsWith('view:'))?.slice(5);
      const target = route.find(p => p.startsWith('arch:'))?.slice(5);
      directTab = tab && tab !== 'browse' && !state.archManifestMissing && (!target || target === state.arch)
        && [...document.querySelectorAll('#viewTabs a.tab')].some(a => a.dataset.view === tab) && viewAvailable(tab);
      if (directTab && tab === 'search') state.view = 'search';
    }
    if (!state.schemaDeferred) {
      indexSchema();
      if (!directTab) renderEmptyState();
      renderHeaderStats();
      renderSidebar();
      renderCategoryChips();
    }
    bindTabs();
    bindSearch();
    bindHexDecoder();
    bindKeyboard();
    bindGlobalSassSearch();
    bindXrayButtons();
    bindArchPinnedLinks();
    bindSassLines();
    // reapplyHash opens the requested tab. Painting the Atlas first would
    // request its index even on a direct Search or PTX link.
    if (!directTab) switchView(state.view);
    initVizFullscreen();
    applySidebarState();
    lifecycle.listen(document.getElementById('btnToggleSidebar'), 'click', () => withSchema(toggleSidebar));
    bindInstructionList();
    lifecycle.listen(document.getElementById('opDrawerClose'), 'click', closeOpDrawer);
    if (!state.schemaDeferred) renderCoverage();
    // PTX↔SASS renders on tab-open — the correlation JSON is ~10 MB gzipped.
    bindPtxSearch();
    // Navigation listeners own their registration before applying a possibly hostile initial fragment.
    lifecycle.activate(window, {popstate: onPopState, hashchange: onHashChange, message: onArchDiffMessage}, () => {
      applyKernelScopeArchHint();
      reapplyHash();
      replaceNav();
    }, err => console.error('initial hash application failed:', err));
    const note = document.getElementById('bootLoadingNote');
    if (!hydration) { note?.remove(); return; }
    if (note) note.textContent = 'ISA ready — loading optional evidence…';
    await hydration;
    if (!lifecycle.alive) return;
  } catch (err) {
    if (!lifecycle.alive) return;
    console.error('boot failed:', err);
    state.evidenceLoading = false;
    state.witnessDefaultsStatus = 'unreachable';
    const notice = document.querySelector('#detailBitlayout .witness-channel-warn');
    if (notice) notice.textContent = '⚠ ' + witnessChannelNotice(false, null, 'unreachable');
    document.getElementById('bootLoadingNote')?.remove();
    bootFailureBanner(err);
  }
}

// Escape closes the drawer only after local popup handlers had their turn.
function bindKeyboard() {
  lifecycle.listen(document, 'keydown', (e) => {
    if (e.key !== 'Escape' || e.defaultPrevented) return;
    if (opDrawerOpen()) {
      closeOpDrawer();
      e.preventDefault();
      return;
    }
    const tgt = e.target;
    if (tgt && (tgt.tagName === 'INPUT' || tgt.tagName === 'TEXTAREA' || tgt.isContentEditable)) {
      tgt.blur();
      e.preventDefault();
      return;
    }
    if (document.body.classList.contains('m-sidebar-open') || listOverOpen()) {
      document.body.classList.remove('m-sidebar-open');
      closeListOver();
      updateSidebarButton();
      e.preventDefault();
    }
  });
}

// The viewer page: loads the schema and renders it client-side.
export function mountViewer(hostDocument) {
  bindViewerLifetime(new Lifetime(hostDocument.body));
  lifecycle.listen(window, 'pagehide', event => { if (!event.persisted) lifecycle.close(); });
  let rowWindowResizeT = null;
  lifecycle.listen(window, 'resize', () => {
    lifecycle.cancelTimeout(rowWindowResizeT);
    rowWindowResizeT = lifecycle.timeout(() => {
      document.querySelectorAll('[data-rows]').forEach(sizeRowWindow);
    }, 150);
  });


  const api = {state, ready: boot(), close: () => { lifecycle.close(); return lifecycle.errors; }};
  lifecycle.own(() => {
    closeOpDrawer();
    exitVizFullscreen('hashchange');
    for (const id of ['ptxCoCard', 'ptxTripleCard']) { const node = document.getElementById(id); node?._close?.(); node?.remove(); }
    for (const id of ['ptxExPanel', 'cutileExPanel']) { const node = document.getElementById(id); if (node) { closePairExamples(node); node.remove(); } }
    atlasCtl?.destroy(); ptxMapCtl?.destroy();
    hideTimingLaw(document.getElementById('timingLawHost'));
    clearDetailPanel(false);
    document.getElementById('detailModebar')?.remove();
    if (window._viewer?.state === state) delete window._viewer;
  });
  return api;
}

export const viewer = typeof document === 'undefined' ? null : mountViewer(document);
