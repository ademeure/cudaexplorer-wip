// Architectures (manifest, switcher, banner), schema indexing, the sidebar list and the search box.
import { FULL_VIEWER_VIEWS, VIEW_CAPABILITY, archAssetUrl, archCapability, archEntry, bestViewForArch,
  escapeHtml, hydrateBootEvidence, lifecycle, loadArchAux, loadCov, loadSampleable, loadWitnessDefaults, lsSet,
  opOnFp64Datapath, sampleableCache, schemaCache, state, viewAvailable, witnessDefaultsCache } from './core.js';
import { CATEGORY_ORDER, NO_CATEGORY, askPipes, compareGroups, forgetFailedPipes, groupOf as groupIn, nvidiaCategory,
  pipesArrived, pipesNote, pipesNow } from './groups.js';
import { buildOpHash, buildViewHash, closeOpDrawer, fetchJson, fetchJsonOrNull, fetchPackedSchema, opDrawerOpen, pushNav,
  reapplyHash, refreshOpDrawerChrome, replaceNav, switchView, updateSidebarButton } from './nav.js';
import { atlasShown, isOpcodeHexQuery, labTabLit, openInstructionMap, openLabTab, renderDetail, setDetailMode, syncDetailMode,
  takeAtlasWord, variantHexBlob, variantSearchBlob } from './detail.js';
import { attestArchIndex } from './evidence.js';
import { corpusState, resetCorpusForArch } from './corpus.js';
import { runCorpusSearch } from './results.js';
import { buildSiblingSeenIndex, clearHexResult, renderBitmapView } from './decode.js';
import { renderCoverage } from './xray.js';
import { sassLinesArchChanged } from './asmpanel.js';

// Every request names the selected arch, so a copied URL or stale response cannot fall through to another SM.
function archBody() { return state.arch ? { arch: state.arch } : {}; }
function archQuery() { return state.arch ? '&arch=' + encodeURIComponent(state.arch) : ''; }

// Separate from initArchSwitcher so the warming re-poll does not re-attach the change listener.
function refreshArchOptions() {
  const sel = document.getElementById('archSelect');
  if (!sel) return;
  const list = state.archList.length ? state.archList : [{ arch: state.archPrimary, primary: true }];
  sel.innerHTML = list.map(a => {
    const status = proofKind(a);
    const suffix = status === 'candidate' ? ' — candidate' : !archCapability('schema', a.arch) ? ' — data' : '';
    // The headline shows in the picker only while an arch falls short.
    const att = attestHeadline(a.arch);
    const rate = att && !att.complete ? `  ·  ${att.text}` : '';
    return `<option value="${a.arch}"${a.arch === state.arch ? ' selected' : ''}>` +
      `${displayArch(a.arch)}${suffix}${rate}</option>`;
  }).join('');
  sel.disabled = list.length < 2;
}

// Reasons to re-poll /api/archs: loading (boot fetch failed), warming (corpus index parsing), degraded
// (a federation member is down). One chained poller with a per-reason policy.
let _archWarmPolls = 0;
// The small gallery can serve searches before historical evidence is ready.
// Give the first search a head start, then check once for that short load.
// Slow loads keep the regular cadence and back off after about five minutes.
function warmPollDelay() {
  const attempt = _archWarmPolls++;
  if (!attempt && state.archList.some(a => a.capabilities?.corpus_search && a.counts?.example_heads?.length))
    return 1000;
  return attempt > 60 ? 30000 : 5000;
}

const ARCH_POLL = {
  loading: { delay: () => 3000, single: false, paint: false,
    again: () => false },
  warming: { delay: warmPollDelay,
    single: false, paint: false, again: resp => !!resp.corpus_warming },
  // Paints every poll: with two dark members, the one that recovers first must light up now.
  degraded: { delay: () => 60000, single: true, paint: true,
    again: () => !!state.corpusDegraded },
};
const _archPolling = {};

function installArchManifest(resp) {
  if (Array.isArray(resp.archs) && resp.archs.length) state.archList = resp.archs;
  state.archManifestMissing = false;
  state.archManifestFailed = false;
  state.corpusWarming = !!resp.corpus_warming;
  state.corpusError = resp.corpus_error || null;
  state.corpusRefusals = resp.corpus_refusals || [];
  state.corpusAbsent = !!resp.corpus_absent;
  // false only for an install with no corpus by design (serve.py --corpus-expected 0)
  state.corpusExpected = resp.corpus_expected !== false;
  state.corpusDegraded = resp.corpus_degraded || null;
  // true only on a shared studio (VIEWER_SHARED), which keeps nvdisasm and the Followed-by search off
  state.shared = resp.shared === true;
  state.cudaOnly = resp.cuda_only || {};
  state.referenceOnly = resp.reference_only || '';
  state.localAssembly = !!(state.referenceOnly && resp.local_assembly);
  if (state.referenceOnly && !state.localAssembly) {
    const check = document.getElementById('btnSassLines');
    if (check) {
      check.disabled = true;
      check.title = state.referenceOnly;
    }
  }
  // the server's own sentences for what is off there (server/disasm.py), so the page keeps no copy
  state.sharedSentences = (state.shared && resp.shared_sentences) || {};
  // true only on a public install (VIEWER_PUBLIC), whose page shows no corpus-audit headline and no stale-artifact
  // warning
  state.publicInstall = resp.public === true;
}

// A shared studio's corpus search has no Followed-by row: its sentence stands there, and a B pattern already
// typed is cleared. refreshArchUi calls it, so every manifest the page installs (at boot, or recovered by a
// poll) shows it; a B pattern a later deep link carries is never sent (app/results.js runCorpusSearch).
function showSharedSearch() {
  if (!state.shared) return;            // the page as index.html draws it
  for (const el of document.querySelectorAll('[data-followed-by]')) el.hidden = true;
  const off = document.getElementById('corpusProxOff');
  if (off) {
    off.textContent = state.sharedSentences.followed_by || '';
    off.hidden = false;
  }
  const inpB = document.getElementById('corpusSearchB');
  if (inpB) inpB.value = '';
}

// The one union refresh set: letting it drift per poller broke round 1.
function refreshArchUi(wasWarming) {
  if (wasWarming && !state.corpusWarming) onCorpusWarmSettled();
  showSharedSearch();
  refreshArchOptions();
  updateArchBanner();
  // The headline is unavailable while warming.
  refreshAttestHeadline();
  // Honor a parked deep link to a then-unknown arch only if the reader has not navigated since boot.
  const pend = state.pendingArchHash;
  state.pendingArchHash = null;
  if (pend && state.arch === state.archPrimary && !state.selectedOp && state.view === 'browse'
      && state.archList.some(a => a.arch === pend.arch)) {
    history.replaceState(null, '', pend.hash);
    reapplyHash();
  }
}

function pollArchs(reason) {
  const pol = ARCH_POLL[reason];
  if (pol.single) {
    if (_archPolling[reason]) return;
    _archPolling[reason] = true;
  }
  const tick = () => lifecycle.timeout(async () => {
    const resp = await fetchJsonOrNull('api/archs');
  if (!lifecycle.alive) return;
    // A transport miss says nothing about the server's state.
    if (!resp) { tick(); return; }
    const wasWarming = state.corpusWarming;
    installArchManifest(resp);
    const again = pol.again(resp);
    if (again && !pol.paint) { tick(); return; }
    refreshArchUi(wasWarming);
    if (again) { tick(); return; }
    if (pol.single) _archPolling[reason] = false;
    pollArchsHandOff();
  }, pol.delay());
  tick();
}

function pollArchsHandOff() {
  if (state.corpusWarming) pollArchs('warming');
  else if (state.corpusDegraded) pollArchs('degraded');
}

// Guarded: the warm timer can beat boot indexing.
function refreshAttestHeadline() {
  if (!state.opList?.length) return;
  try { renderHeaderStats(); } catch (e) { console.warn('headerStats', e); }
}

function noteDegradedSearch() {
  // Unconditional: the search already proved degradation, so a failed manifest fetch must not stop recovery.
  pollArchs('degraded');
  fetchJsonOrNull('api/archs').then(lifecycle.guard((resp) => {
    if (!resp) return;
    const wasWarming = state.corpusWarming;
    installArchManifest(resp);
    refreshArchUi(wasWarming);
  }));
}

// Warm settled: witness misses and sidecars may now exist. Refresh evidence without replacing an editor or its draft.
async function onCorpusWarmSettled() {
  const arch = state.arch;
  const seq = lifecycle.version('archSwitch');
  sampleableCache.clear();
  witnessDefaultsCache.clear();
  if (!arch || state.schemaDeferred) return;
  const [cov, witnessVks, defaults] = await Promise.all([
    loadCov(arch), loadSampleable(arch), loadWitnessDefaults(arch),
  ]);
  if (!lifecycle.alive) return;
  if (arch !== state.arch || seq !== lifecycle.version('archSwitch')) return;
  Object.assign(state, { witnessVks, witnessDefaults: defaults.defaults,
    witnessDefaultsStatus: defaults.status, witnessDefaultsOffNote: defaults.off_note || null });
  document.getElementById('detailBitlayout')?._adoptReadyDefault?.();
  if (cov && !state.perVariantCov) {
    state.perVariantCov = cov;
    renderCoverage();
    if (state.selectedOp) renderDetail(true);
  }
}

function initArchSwitcher() {
  const sel = document.getElementById('archSelect');
  if (!sel) return;
  refreshArchOptions();
  lifecycle.listen(sel, 'change', () => {
    const requestedArch = sel.value;
    sel.disabled = true;
    switchArch(requestedArch).catch(lifecycle.guard(err => {
      sel.value = state.arch;
      archSwitchFailedNotice(requestedArch, err);
    })).finally(lifecycle.guard(() => {
      // Read the list live: a boot closure would pin the one-entry fallback when the manifest arrives late.
      sel.disabled = (state.archList.length || 1) < 2;
    }));
  });
  updateArchBanner();
}

function displayArch(arch) { return String(arch || '').replace(/^sm_/, 'SM '); }

// Bare SM number for dense chip rows. The served set never has both sm_N and sm_Na, so this is collision-free.
function shortArch(arch) { return String(arch || '').replace(/^sm_/, '').replace(/a$/, ''); }

function proofKind(entry = archEntry()) {
  if (!entry) return 'unavailable';
  if (!archCapability('schema', entry.arch)) return 'data';
  const proof = entry.proof || entry.validation || {};
  const raw = String(proof.status || entry.status || entry.tier || '') .toLowerCase();
  if (/(candidate|incomplete|partial|experimental|legacy|draft|warning)/.test(raw))
    return 'candidate';
  if (['exact', 'published', 'complete', 'proven', 'validated',
       'strong-100', 'strong_100', 'strong 100'].includes(raw))
    return 'exact';
  return 'unavailable';
}

function proofLabel(entry = archEntry()) {
  if (state.localAssembly) return 'offline assembly';
  if (state.referenceOnly) return 'reference mode';
  if (!entry) return 'loading…';
  if (proofKind(entry) === 'candidate') return 'candidate';
  if (!archCapability('schema', entry.arch)) return 'data only';
  return 'instruction viewer';
}

function proofDetail(entry = archEntry()) {
  return state.referenceOnly || (entry?.caveats || []).join(' · ');
}

function updateArchTabs() {
  document.querySelectorAll('#viewTabs .tab').forEach(tab => {
    // Stash index.html's static tooltip once; tooltips.js holds the title in data-kstip while hovered.
    if (tab.dataset.baseTitle === undefined) {
      tab.dataset.baseTitle = tab.getAttribute('title') ||
                              tab.getAttribute('data-kstip') || '';
    }
    // Keep the href arch-qualified, or a middle-click new tab opens the server-default SM. The Encoding Lab tab is a
    // button: the lab has no address of its own.
    if (tab.hasAttribute('href'))
      tab.setAttribute('href', buildViewHash(tab.dataset.view));
    const available = viewAvailable(tab.dataset.view);
    tab.classList.toggle('arch-unavailable', !available);
    tab.setAttribute('aria-disabled', available ? 'false' : 'true');
    if (!available) {
      tab.title = viewUnavailableReason(tab.dataset.view);
    } else if (tab.dataset.baseTitle) {
      tab.title = tab.dataset.baseTitle;
    } else {
      // Clear the tooltips.js stash too, or a hovered tab's title would come back on mouseleave.
      tab.removeAttribute('title');
      tab.removeAttribute('data-kstip');
    }
  });
}

const _siblingSeenCache = new Map();      // arch -> buildSiblingSeenIndex result
const schemaRequests = new Map();

// A reader can ask for the list, then the Atlas, while the same file is
// in flight. Share that transfer. A failed request can always be retried.
async function fetchArchSchema(arch) {
  if (schemaCache.has(arch)) return schemaCache.get(arch);
  if (schemaRequests.has(arch)) return schemaRequests.get(arch);
  const entry = archEntry(arch);
  const url = archAssetUrl(arch, 'schema') || entry.schema_url || entry.url || `schemas/${arch}/schema.json`;
  const pending = fetchPackedSchema(url, 30000).then(lifecycle.guard(schema => {
    if (schema?.arch && schema.arch !== arch) throw new Error('The schema is for a different architecture.');
    schemaCache.set(arch, schema);
    return schema;
  }));
  schemaRequests.set(arch, pending);
  try { return await pending; }
  finally { schemaRequests.delete(arch); }
}

// Corpus Search opens without loading any instruction tables. Keep the
// results and their scroll position until the first tool really needs them.
function withSchema(action) {
  if (!state.schemaDeferred) { action(); return; }
  const arch = state.arch, hash = location.hash, seq = lifecycle.advance('schemaAction');
  const current = () => state.arch === arch && lifecycle.version('schemaAction') === seq;
  const stats = document.getElementById('headerStats');
  stats.textContent = 'Loading instructions…';
  fetchArchSchema(arch).then(lifecycle.guard(schema => {
    if (!current()) return;
    stats.textContent = '';
    if (location.hash !== hash) return;
    state.schema = schema;
    state.schemaDeferred = false;
    state.evidenceLoading = true;
    state.siblingSeen = buildSiblingSeenIndex(schema);
    indexSchema();
    renderHeaderStats();
    renderSidebar();
    renderCategoryChips();
    renderEmptyState();
    renderCoverage();
    document.getElementById('archSwitchFail')?.remove();
    hydrateBootEvidence(arch, schema).catch(lifecycle.guard(err => console.warn('ISA evidence', err)));
    action();
  }), lifecycle.guard(err => {
    if (!current()) return;
    stats.textContent = '';
    if (location.hash === hash) archSwitchFailedNotice(arch, err, () => {
      history.replaceState(null, '', hash);
      withSchema(action);
    });
  }));
}

async function switchArch(arch) {
  const seq = lifecycle.advance('archSwitch');
  if (arch === state.arch) return;
  lifecycle.advance('schemaAction');
  const corpusRun = lifecycle.version('corpus');
  const entry = archEntry(arch);
  if (!entry) throw new Error(`unknown architecture ${arch}`);
  clearHexResult();
  // An open drawer shows the old arch's detail.
  closeOpDrawer();
  const hasSchema = archCapability('schema', arch);
  const deferred = hasSchema && state.view === 'search' && viewAvailable('search', arch)
    && document.getElementById('sassLines')?.hidden;
  const [schema, cov, witnessVks, witnessDefaults, aux] = deferred ? [] : await Promise.all([
    hasSchema ? fetchArchSchema(arch) : null, loadCov(arch), loadSampleable(arch),
    loadWitnessDefaults(arch), loadArchAux(arch),
  ]);
  if (!lifecycle.alive) return;
  if (seq !== lifecycle.version('archSwitch')) return;
  const keepOp = state.selectedOp;
  const keepVKey = state.selectedVariant ? String(state.selectedVariant) : null;
  const keepVSig = keepVKey ? keepVKey.replace(/^\d+\./, '') : null;
  state.arch = arch;
  clearHexResult(); sassLinesArchChanged();
  // "Real on this SM" is unanswerable without an attestation artifact.
  if (state.variantAttestFilter === 'this' && attestArchIndex(arch) < 0)
    state.variantAttestFilter = 'all';
  state.schema = schema || null;
  state.schemaDeferred = deferred;
  state.rwAnn = null;
  state.witnessVks = witnessVks;
  state.witnessDefaults = witnessDefaults?.defaults ?? null;
  state.witnessDefaultsStatus = witnessDefaults?.status ?? null;
  state.witnessDefaultsOffNote = witnessDefaults?.off_note ?? null;
  state.coverage = aux?.coverage || null;
  state.samples = aux?.samples || null;
  state.perVariantCov = cov || null;
  state.descriptions = aux?.descriptions || null;
  state.modNames = aux?.modNames || null;
  state.unverified = aux?.unverified || null;
  state.modOrder = aux?.modOrder || schema?._modifier_order || {};
  state.ptxCorr = null;
  state.ptxCorrArch = null;
  state.ptxCorrLoading = null;
  state.tileir = null;
  state.tileirArch = null;
  state.tileirLoading = null;
  state.cutileArch = null;
  state.cutileOpsArch = null;
  if (schema) {
    let ss = _siblingSeenCache.get(arch);
    if (!ss) {
      ss = buildSiblingSeenIndex(schema);
      _siblingSeenCache.set(arch, ss);
    }
    state.siblingSeen = ss;
  } else { state.siblingSeen = new Map(); }
  // Opcode names are the cross-arch join key (variant keys carry an arch prefix): re-land on the same op,
  // and on the same variant shape when exactly one key matches minus the prefix.
  state.selectedOp = null;
  state.selectedVariant = null;
  indexSchema();
  renderHeaderStats();
  renderCategoryChips();
  if (!deferred) renderCoverage();
  updateArchBanner();
  // A search started while the tables loaded went to the old SM, and the reset below drops it. It runs again
  // for this SM once the index says which filters apply, as the address already says.
  const searched = lifecycle.version('corpus') !== corpusRun
    && (corpusState.query || corpusState.fileRe || corpusState.dirRe);
  const corpusMeta = resetCorpusForArch();
  const corpusReset = lifecycle.version('corpus');
  const targetView = viewAvailable(state.view) ? state.view : bestViewForArch(arch);
  const keep = schema && keepOp && (targetView === 'browse' || targetView === 'bits') ? state.opList.find(o => o.name === keepOp) : null;
  if (keep) {
    switchView(targetView);
    selectOp(keep.name);
    if (keepVKey) {
      const bySig = keep.variants.filter(
        v => v.key.replace(/^\d+\./, '') === keepVSig);
      const hit = keep.variants.find(v => v.key === keepVKey) || (bySig.length === 1 ? bySig[0] : null);
      if (hit && hit.key !== state.selectedVariant) {
        state.selectedVariant = hit.key;
        renderDetail();
        if (targetView === 'bits') renderBitmapView();
      }
    }
  } else {
    const di = document.getElementById('detailInner');
    if (di) {
      di.innerHTML = '<div class="empty-state" id="emptyStateMsg">' +
        '<h2>Select an opcode</h2><p id="emptyStateSub"></p></div>';
    }
    renderEmptyState();
    renderSidebar();
    switchView(targetView);
  }
  replaceNav();
  if (searched) corpusMeta.then(lifecycle.guard(() => {
    // Not if the reader has typed another pattern since: it runs when they press Enter.
    const typed = (document.getElementById('corpusSearch')?.value || '').trim();
    if (state.arch === arch && state.view === 'search' && lifecycle.version('corpus') === corpusReset
        && typed === corpusState.query) runCorpusSearch(0);
  }));
  const sel = document.getElementById('archSelect');
  if (sel && sel.value !== arch) sel.value = arch;
  const failStrip = document.getElementById('archSwitchFail');
  if (failStrip) failStrip.remove();
}

function viewLabel(view) {
  const tab = document.querySelector(`#viewTabs .tab[data-view="${view}"]`);
  // The bit map has no tab of its own: instruction pages link to it.
  return tab ? (tab.childNodes[0]?.textContent || tab.textContent).trim() : ({ bits: 'Bit map' }[view] || view);
}

function viewUnavailableReason(view) {
  const label = viewLabel(view);
  const cap = VIEW_CAPABILITY[view];
  return state.referenceOnly && FULL_VIEWER_VIEWS.includes(view)
    ? state.referenceOnly
    : state.corpusWarming && (cap === 'corpus' || cap === 'coverage')
    ? `${label} is warming up — the corpus index is still loading after a server restart`
    : cap === 'corpus' && state.corpusAbsent && !state.corpusExpected
      ? `${label} is not part of this install: it ships no corpus`
      : `${displayArch(state.arch)} does not publish ${label} data`;
}

// A tab click or a link to a view this viewer cannot show says why, rather than doing nothing or landing elsewhere
// without a word. `shown` is the view a link opened instead.
function viewUnavailableNotice(view, shown) {
  const b = document.getElementById('archBanner');
  if (!b || !b.parentNode) return;
  let strip = document.getElementById('viewUnavailable');
  if (!strip) {
    strip = document.createElement('div');
    strip.id = 'viewUnavailable';
    strip.className = 'arch-switch-fail view-notice';
    strip.setAttribute('role', 'status');
    b.parentNode.insertBefore(strip, b.nextSibling);
  }
  const fullOnly = state.referenceOnly && FULL_VIEWER_VIEWS.includes(view);
  let why = fullOnly ? 'It needs the full viewer on Linux or Modal.' : viewUnavailableReason(view);
  if (fullOnly && view === 'disasm') why = 'Start this viewer with --sass PATH, or open the full viewer on Linux or Modal.';
  const instead = shown && shown !== view ? `, so ${viewLabel(shown)} opened instead` : '';
  strip.innerHTML = `<span><b>${escapeHtml(viewLabel(view))}</b> is not available here${escapeHtml(instead)}. `
    + `${escapeHtml(why)}${/[.!?]$/.test(why) ? '' : '.'}</span>`
    + '<button class="btn-reset" id="viewUnavailableDismiss" aria-label="Dismiss">✕</button>';
  lifecycle.listen(strip.querySelector('#viewUnavailableDismiss'), 'click', () => strip.remove());
}

function archSwitchFailedNotice(arch, err, retry = () => switchArch(arch)) {
  replaceNav();
  const b = document.getElementById('archBanner');
  if (!b || !b.parentNode) return;
  let strip = document.getElementById('archSwitchFail');
  if (!strip) {
    strip = document.createElement('div');
    strip.id = 'archSwitchFail';
    strip.className = 'arch-switch-fail';
    strip.setAttribute('role', 'status');
    b.parentNode.insertBefore(strip, b.nextSibling);
  }
  const why = String((err && err.message) || err || 'load failed');
  strip.innerHTML = `Could not open <b>${escapeHtml(displayArch(arch))}</b>. `
    + `${escapeHtml(why)}${/[.!?]$/.test(why) ? '' : '.'} This viewer is still showing ${escapeHtml(displayArch(state.arch))}. `
    + (retry ? `<button class="btn-reset" id="archSwitchRetry">retry</button>` : '')
    + `<button class="btn-reset" id="archSwitchDismiss" aria-label="Dismiss">✕</button>`;
  if (retry) lifecycle.listen(strip.querySelector('#archSwitchRetry'), 'click', () => {
    strip.remove();
    Promise.resolve(retry()).catch(lifecycle.guard(e2 => archSwitchFailedNotice(arch, e2, retry)));
  });
  lifecycle.listen(strip.querySelector('#archSwitchDismiss'), 'click',
    () => strip.remove());
}

function updateArchBanner() {
  const b = document.getElementById('archBanner');
  if (!b) return;
  const entry = archEntry();
  const proof = document.getElementById('archProofBadge');
  // No manifest yet is a loading state: a quiet line with a spinner, never proof-status words.
  if (!entry && state.archManifestMissing) {
    const failed = !!state.archManifestFailed;
    if (proof) {
      proof.className = 'arch-proof-badge is-loading';
      proof.textContent = failed ? proofLabel(entry) : 'loading…';
      proof.removeAttribute('title'); proof.removeAttribute('data-kstip');
    }
    b.hidden = false;
    b.className = 'arch-banner is-loading';
    b.innerHTML = '<span class="arch-loading-spin" aria-hidden="true"></span><span class="arch-summary-note">'
      + (failed ? 'Architecture details did not load — retrying in the background; browsing works meanwhile.'
        : `Loading ${escapeHtml(displayArch(state.arch))} details…`) + '</span>';
    updateArchTabs();
    const searchLabel = document.getElementById('searchArchLabel');
    if (searchLabel) searchLabel.textContent = displayArch(state.arch);
    return;
  }
  const kind = proofKind(entry);
  const label = proofLabel(entry);
  const detail = proofDetail(entry);
  if (proof) {
    proof.className = `arch-proof-badge is-${kind}`;
    proof.textContent = label;
    if (detail) proof.title = detail;
    else { proof.removeAttribute('title'); proof.removeAttribute('data-kstip'); }
  }
  const counts = entry?.counts || {};
  const countBits = [];
  if (Number.isFinite(Number(counts.variants)))
    countBits.push(`${Number(counts.variants).toLocaleString()} variants`);
  if (Number.isFinite(Number(counts.instructions)))
    countBits.push(`${Number(counts.instructions).toLocaleString()} searchable instructions`);
  let note = detail || countBits.join(' · ') ||
    (kind === 'data' ? 'Search and correlation data are available; no sanctioned schema is published.'
      : 'Availability is reported by this deployment.');
  if (state.publicInstall && state.corpusDegraded) {
    const reasons = Object.entries(state.corpusDegraded.members).map(([name, reason]) => name + ': ' + reason);
    note = (state.corpusAbsent ? 'Corpus search is off. ' : 'Some corpus members are unavailable. ')
      + 'The server will retry ' + reasons.join('; ') + '. ' + note;
  }
  else if (state.corpusAbsent && state.corpusError)
    note = 'Corpus search is off because ' + state.corpusError + '. ' + note;
  else if (state.corpusError)
    // A rejected index is not "still loading"; whether a restart is needed depends on the retry daemon.
    note = 'Corpus index FAILED to load — corpus search and kernel views are '
      + 'unavailable for every architecture (' + state.corpusError + '). ' + (state.corpusDegraded
          ? 'The server retries the members in the background and recovers '
            + 'without a restart if one returns. ' : 'Repair the index and restart the viewer. ') + note;
  else if (state.corpusDegraded && !state.corpusWarming) {
    // Degraded is not failed: name the dark arches and keep the rest usable.
    const degArches = Object.keys(state.corpusDegraded.arches || {});
    const reason = Object.values(state.corpusDegraded.members || {})[0] || 'member unavailable';
    note = 'Corpus search DEGRADED — ' + (degArches.length ? degArches.map(displayArch).join(', ') : 'some architectures')
      + ' unavailable (' + reason + '). The server retries automatically; ' + 'other architectures remain searchable. ' + note;
  }
  else if (state.corpusAbsent && state.corpusExpected)
    // No index configured is not a failure. The server looks for one only at startup, so a new one needs
    // a restart. An install with none by design says nothing here.
    note ='No corpus index configured — corpus search is off. Build one with '
      + 'tools/build_corpus_index.py (or set CORPUS_INDEX), then start the viewer again. ' + note;
  else if (state.corpusWarming && counts.example_heads)
    note = 'Corpus Search is ready. The viewer is loading historical evidence. ' + note;
  else if (state.corpusWarming)
    // A full corpus is gigabytes of index (382 s on a busy box), so say minutes, not "a moment".
    note = 'Corpus index is still loading after a server restart (a full corpus takes minutes) — corpus '
      + 'search and counts appear by themselves when it is done. ' + note;
  if (state.corpusRefusals?.length)
    note = 'Corpus search refused ' + state.corpusRefusals.join('; ') + '. ' + note;
  const proofStatus = String((entry?.proof || entry?.validation || {}).status || '');
  const needsNotice = !!state.referenceOnly || kind === 'candidate' || kind === 'data' || !entry ||
    ['stale', 'invalid'].includes(proofStatus) || state.corpusWarming || state.corpusError
    || (state.corpusAbsent && state.corpusExpected) || state.corpusDegraded || state.corpusRefusals?.length;
  b.hidden = !needsNotice;
  b.className = `arch-banner is-${kind}`;
  b.innerHTML = needsNotice
    ? `<span class="arch-summary"><b>${displayArch(state.arch)}</b> · ${escapeHtml(label)}</span><span class="arch-summary-note">${escapeHtml(note)}</span>` : '';
  updateArchTabs();
  const searchLabel = document.getElementById('searchArchLabel');
  if (searchLabel) searchLabel.textContent = displayArch(state.arch);
}

// Synthesized by the oracle-probe learner: `<opcode>.SYNTH_<operands>`.
function isSynthKey(key) {
  const sig = String(key || '').split('.')[1] || '';
  return sig.startsWith('SYNTH_');
}

// Window and value: some schemas contain both [0,12] and [1,11] opcode windows.
function primaryOpcodeKey(v) {
  return JSON.stringify([
    v.opcode?.start ?? null, v.opcode?.len ?? null, v.opcode?.value ?? null,
  ]);
}

function indexSchema() {
  state.schemaIndexPending = false;
  const variants = state.schema?.variants || {};
  const byOp = new Map();
  for (const [key, v] of Object.entries(variants)) {
    const op = v.base_name || key.split('.')[1] || key;
    if (!byOp.has(op)) byOp.set(op, []);
    byOp.get(op).push({ key, ...v });
  }
  // _merged_variants tombstones (vk -> {into, reason}) are not browsable: deep links alias to the target.
  state.mergedInto = new Map();
  const mergedByOp = new Map();
  const mv = state.schema?._merged_variants;
  if (mv && typeof mv === 'object') {
    for (const [k, rec] of Object.entries(mv)) {
      const into = rec && typeof rec === 'object' ? String(rec.into || '') : '';
      if (!into || variants[k]) continue;
      state.mergedInto.set(k, { into, reason: String(rec.reason || '') });
      const opName = variants[into]?.base_name || null;
      if (!opName || !byOp.has(opName)) continue;
      if (!mergedByOp.has(opName)) mergedByOp.set(opName, []);
      mergedByOp.get(opName).push(
        { key: k, into, reason: String(rec.reason || '') });
    }
  }
// A SYNTH twin folds into a real sibling only when the sibling decode-subsumes it and is evidenced; a
// SYNTH any corpus row routes to stays visible.
  state.synthAlias = new Map();
  const synthFolds = new Map();
  const winSet = parts =>
    new Set((parts || []).map(p => `${p.start}.${p.len}.${p.value}`));
  const jsonSet = arr => new Set((arr || []).map(x => JSON.stringify(x)));
  const subsetOf = (a, b) => [...a].every(x => b.has(x));
  const operandSig1 = o => `${o.index}|${o.kind}|${JSON.stringify(o.bits || [])}`;
// The synth's operands must be an ordered bit-exact subsequence of the real's, every extra operand an
// elidable predicate. index|kind alone is unsafe: the same kind can read different bit windows.
  const operandSubseqElidable = (synth, real) => {
    const want = (synth.operands || []).map(operandSig1);
    let i = 0;
    for (const o of (real.operands || [])) {
      if (i < want.length && operandSig1(o) === want[i]) { i++; continue; }
      if (!(o.kind === 'P' && o.emit === 'nonsentinel')) return false;
    }
    return i === want.length;
  };
  const realSubsumes = (real, synth) =>
    primaryOpcodeKey(real) === primaryOpcodeKey(synth) && subsetOf(winSet(synth.opcode_parts), winSet(real.opcode_parts))
    && subsetOf(winSet(synth.reserved_bits), winSet(real.reserved_bits))
    && subsetOf(jsonSet(synth.route_when), jsonSet(real.route_when)) && subsetOf(jsonSet(synth.routing_disqualify),
                jsonSet(real.routing_disqualify)) && operandSubseqElidable(synth, real);
  const realEvidenced = r =>
    (state.perVariantCov?.[r.key]?.total || 0) > 0 || (r.gold_rows || 0) > 0;
  for (const [name, vs] of byOp.entries()) {
    // Absent pending proof must not fold away a real variant.
    if (state.evidenceLoading) continue;
    const reals = vs.filter(v => !isSynthKey(v.key));
    if (!reals.length) continue;
    for (let i = vs.length - 1; i >= 0; i--) {
      const v = vs[i];
      if (!isSynthKey(v.key)) continue;
      const attested = state.attestMatrix?.variants?.[v.key];
      if ((state.perVariantCov?.[v.key]?.total || 0) > 0
          || (Array.isArray(attested) && attested.some(n => n > 0)) || state.witnessVks?.has(v.key)) continue;
      const cands = reals.filter(r =>
        r.ins_key === v.ins_key && realEvidenced(r) && realSubsumes(r, v));
      if (!cands.length) continue;
      // The most-evidenced sibling, never last-write-wins.
      cands.sort((a, b) =>
        ((state.perVariantCov?.[b.key]?.total || 0)
          - (state.perVariantCov?.[a.key]?.total || 0)) || ((b.gold_rows || 0) - (a.gold_rows || 0)));
      state.synthAlias.set(v.key, cands[0].key);
      vs.splice(i, 1);
      synthFolds.set(name, (synthFolds.get(name) || 0) + 1);
    }
  }
  state.opList = [];
  for (const [name, vs] of byOp.entries()) {
    const cat = nvidiaCategory(name, state.arch || state.archPrimary);
    vs.sort((a, b) => (b.gold_rows || 0) - (a.gold_rows || 0) || (a.opcode?.value ?? 0) - (b.opcode?.value ?? 0)
      || (a.ins_key || a.key).localeCompare(b.ins_key || b.key));
    state.opList.push({ name, variants: vs, category: cat,
                        synthFolded: synthFolds.get(name) || 0,
                        merged: mergedByOp.get(name) || [] });
  }
  state.opList.sort((a, b) =>
    CATEGORY_ORDER.indexOf(a.category) - CATEGORY_ORDER.indexOf(b.category) || a.name.localeCompare(b.name));
}

// The list's order (state.groupBy): A–Z, NVIDIA's categories, or the arch's pipes as app/groups.js orders them, which
// the atlas's map reads too. Until the pipes have loaded, and on an arch without them, the list keeps NVIDIA's
// categories.
function listArch() { return state.arch || state.archPrimary; }
function listGroups() {
  if (state.groupBy === 'alpha') return { ops: [...state.opList].sort((a, b) => a.name.localeCompare(b.name)), groupOf: null };
  const pipes = state.groupBy === 'pipe' ? pipesNow(listArch()) : null;
  if (!(pipes instanceof Map)) return { ops: state.opList, groupOf: op => op.category };
  const groupOf = op => groupIn('pipe', pipes, op.name);
  const ops = [...state.opList].sort((a, b) => compareGroups('pipe', groupOf(a), groupOf(b)) || a.name.localeCompare(b.name));
  return { ops, groupOf };
}
// The Group by buttons' state, the pipes' first ask, and a line while they load or when the arch has none. The list
// is drawn again when they land (bindSearch's pipesArrived listener).
function pipeGroupingNote() {
  document.querySelectorAll('#groupBy [data-group]').forEach(b =>
    b.setAttribute('aria-pressed', String(b.dataset.group === state.groupBy)));
  const arch = listArch();
  if (state.groupBy !== 'pipe' || !arch) return '';
  if (pipesNow(arch) === undefined) askPipes(arch, fetchJson);
  const note = pipesNote(arch), got = pipesNow(arch);
  if (!note) return '';
  const failed = !!got && typeof got === 'object' && !(got instanceof Map);
  return `<div class="pipe-filter-banner"><span>${escapeHtml(note)}${failed ? ' Choose HW pipeline to try again.' : ''}</span></div>`;
}

function renderEmptyState() {
  if (atlasShown() && !state.selectedOp) syncDetailMode();
  const sub = document.getElementById('emptyStateSub');
  if (!sub) return;
  const ops = state.opList;
  const featured = ['FFMA', 'DFMA', 'LDG', 'IADD3'].filter(name => ops.some(o => o.name === name));
  if (!featured.length && ops.length) featured.push(ops[0].name);
  sub.innerHTML = `<span class="empty-intro">Read an instruction, inspect its encoding, and compare the decode with nvdisasm.</span>
    <span class="landing-ops">${featured.map(name => `<a href="${buildOpHash(name)}">${escapeHtml(name)} <span aria-hidden="true">→</span></a>`).join('')}</span>
    <span class="landing-count">${ops.length} opcodes · ${ops.reduce((n, op) => n + op.variants.length, 0).toLocaleString()} variants on ${escapeHtml(displayArch(state.arch))}</span>
    <span class="landing-links"><a href="${buildViewHash('isa')}">Find a modifier →</a><a href="${buildViewHash('disasm')}">Decode hex →</a></span>
    <span class="landing-note">Use Timing law to compare pipeline and latency values by architecture.</span>`;
}

// `complete` compares counts, never the percentage (one row short still rounds to 100.0000). Older
// artifacts carry only the weaker `routed` basis, and the tooltip says so.
function attestHeadline(arch = state.arch) {
  if (state.publicInstall) return null;
  const a = archEntry(arch)?.attestation;
  if (!a || !Number.isFinite(a.pct)) return null;
  let text;
  if (a.complete) {
    text = '100%';
  } else {
    const shown = a.pct.toFixed(4);
    text = parseFloat(shown) >= 100 ? '99.9999%' : `${shown}%`;
  }
  const short = Math.max(0, Number(a.rows_undecoded) || 0);
  const cls = a.complete ? 'ok' : (a.pct >= 99.9 ? 'warn' : '');
  const native = a.source_class === 'real-native';
  // Fail toward the weaker claim.
  const strict = a.basis === 'identical';
  const agree = Number(a.rows_agree ?? a.rows_decoded);
  const refused = Number(a.rows_refused_agreed) || 0;
  const tip = `${agree.toLocaleString()} of ` + `${Number(a.rows_total).toLocaleString()} rows of ${displayArch(arch)}'s own ` + (native
        ? 'REAL-COMPILER corpus (source_class real-native — a real compiler ' + 'emitted these on this arch) '
        : `corpus (source_class ${a.source_class || 'unknown'} — NOT ` + 'real-compiler evidence) ') + (strict
        ? 'decode identically to nvdisasm (text equality, audit OK class)'
        : 'route to a variant and render a head (ROUTED count only — this '
          + 'artifact predates the strict text-identity count; rebuild it)')
    + (short ? ` · ${short.toLocaleString()} row${short === 1 ? '' : 's'} ` + (strict ? 'differ' : 'short')
             : ' · zero rows differ') + (strict && refused ? ` · ${refused.toLocaleString()} row${refused === 1 ? '' : 's'} `
          + 'nvdisasm itself refuses (__UNKNOWN_INSTRUCTION) and the schema '
          + 'declines too — counted as agreement' : '') + `${a.cache ? ` · ${a.cache}` : ''}`;
  return { text, cls, tip, complete: !!a.complete, short, strict };
}

function renderHeaderStats() {
  if (state.schemaDeferred) {
    document.getElementById('headerStats').textContent = '';
    return;
  }
  const n_op = state.opList.length;
  const n_var = state.opList.reduce((t, o) => t + o.variants.length, 0);
  document.getElementById('headerStats').innerHTML = `
    <div class="stat"><span class="stat-val">${n_op}</span><span class="stat-label">opcodes</span></div>
    <div class="stat"><span class="stat-val">${n_var.toLocaleString()}</span><span class="stat-label">variants</span></div>

  `;
}

function opPassSummary(op) {
  if (!state.perVariantCov) return null;
  let totalPass = 0, totalFail = 0, testedVariants = 0;
  for (const v of op.variants) {
    const cov = state.perVariantCov[v.key];
    if (!cov || !Object.keys(cov).length) continue;
    const p = (cov.PASS || 0) + (cov.BRANCH_PC_DIFF_ONLY || 0);
    const f = cov.MISMATCH || 0;
    if (p + f > 0) testedVariants++;
    totalPass += p;
    totalFail += f;
  }
  if (testedVariants === 0) return null;
  const pct = totalPass / (totalPass + totalFail);
  return { pct, pass: totalPass, total: totalPass + totalFail, tested: testedVariants };
}

function renderSidebar() {
  document.querySelectorAll('#categoryChips .chip').forEach(chip => {
    const on = chip.classList.contains('chip-fp64') ? state.fp64Filter : state.selectedCategories.has(chip.dataset.category);
    chip.classList.toggle('selected', on); chip.setAttribute('aria-pressed', String(on));
  });
  const ul = document.getElementById('opcodeList');
  const q = state.searchText.toLowerCase();
  const cats = state.selectedCategories;
  let currentCategory = '';
  let html = '';
  const filters = [...cats, ...(state.fp64Filter ? ['FP64 datapath'] : [])];
  const summary = document.getElementById('opcodeFilterSummary');
  if (summary) summary.textContent = filters.length ? `Filters · ${filters.length} active` : 'Filters';
  if (filters.length) html += `<div class="pipe-filter-banner"><span>${filters.map(escapeHtml).join(' · ')}</span>
    <button type="button" class="pipe-filter-clear" id="clearOpcodeFilters">Clear filters</button></div>`;
  html += pipeGroupingNote();
  const { ops: opsIter, groupOf } = listGroups();
  for (const op of opsIter) {
    if (q) {
      const inName = op.name.toLowerCase().includes(q);
// Matches the modifier surface too, so "e5m2" finds the ops encoding it.
      const inVariant = !inName && op.variants.some(v =>
        (v._blob || (v._blob = variantSearchBlob(v))).includes(q));
// Only a hex-shaped query: a bare `0` or `x` must not match every opcode.
      const inHex = !inName && !inVariant && isOpcodeHexQuery(q) && op.variants.some(v =>
          (v._hexBlob != null ? v._hexBlob : (v._hexBlob = variantHexBlob(v))).includes(q));
      if (!inName && !inVariant && !inHex) continue;
    }
    if (cats.size && !cats.has(op.category)) continue;
    if (state.fp64Filter && !opOnFp64Datapath(op)) continue;
    if (groupOf && groupOf(op) !== currentCategory) {
      currentCategory = groupOf(op);
      html += `<div class="category-header">${escapeHtml(currentCategory)}</div>`;
    }
    const isActive = state.selectedOp === op.name ? ' active' : '';
    const summary = opPassSummary(op);
    let pill = '';
    if (summary) {
      const cls = summary.pct >= 1 ? 'ok' : (summary.pct > 0.5 ? 'mid' : 'fail');
      const txt = summary.pct === 1 ? '✓' : `${Math.round(summary.pct * 100)}%`;
      pill = `<span class="pass-pill ${cls}" title="${summary.pass}/${summary.total} corpus rows rebuild bit-exact, across ${summary.tested} variant(s)">${txt}</span>`;
    } else if (state.perVariantCov && op.variants && op.variants.length) {
// Zero audited rows is corpus composition, not compiler behavior.
      pill = `<span class="pass-pill nodata" title="No rows in this arch's audited build corpus. That is corpus composition (probe classes vary per arch), not evidence the compiler avoids this opcode.">∅</span>`;
    }
    const uv = state.unverified?.by_head?.[op.name];
    let uvMark = '';
    if (uv) {
      const anyPass = op.variants.some(v => {
        const c = state.perVariantCov?.[v.key];
        if (!c) return false;
        return (c.PASS || 0) + (c.BRANCH_PC_DIFF_ONLY || 0) > 0;
      });
      const sev = anyPass ? 'soft' : 'hard';
      const tip = anyPass
        ? `${uv.length} of ${op.variants.length} variants lack${uv.length === 1 ? 's' : ''} evidence, but sibling variants passed, so the PSol solver is cross-checked`
        : `${uv.length} of ${op.variants.length} variants lack${uv.length === 1 ? 's' : ''} evidence and no sibling passed: entirely inferred, handle with care`;
      uvMark = `<span class="uv-mark uv-${sev}" title="${escapeHtml(tip)}">${uv.length}</span>`;
    }
// Real anchors: the arch-qualified href makes middle-click open a correct tab.
    html += `<a class="opcode-item${isActive}" data-op="${op.name}" href="${buildOpHash(op.name)}">
      <span class="opcode-name">${op.name}</span>
      ${pill}
      <span class="opcode-meta">${uvMark}${op.variants.length}</span>
    </a>`;
  }
  ul.innerHTML = html;
  const clear = document.getElementById('clearOpcodeFilters');
  if (clear) clear.onclick = lifecycle.guard(() => {
    state.fp64Filter = false; state.selectedCategories.clear();
    replaceNav(); renderSidebar();
  });
}

function renderCategoryChips() {
  const chips = document.getElementById('categoryChips');
  chips.innerHTML = '';
// FP64 lens chip, after the prefix categories: it is orthogonal to them.
  const fp64 = document.createElement('button');
  fp64.type = 'button';
  fp64.className = 'chip chip-fp64';
  fp64.textContent = 'FP64 datapath';
  fp64.title = 'Show only the FP64 datapath: DADD/DMUL/DFMA/' +
    'DSETP/DSET/DMNMX, FP64 tensor (DMMA/UTC*MMA) and F64 converts';
  if (state.fp64Filter) fp64.classList.add('selected');
  fp64.setAttribute('aria-pressed', String(state.fp64Filter));
  lifecycle.listen(fp64, 'click', () => {
    state.fp64Filter = !state.fp64Filter;
    renderSidebar();
  });
  // NVIDIA's categories in NVIDIA's order, and the last group only while an instruction of this arch is in it.
  const unplaced = state.opList.some(op => op.category === NO_CATEGORY);
  for (const name of CATEGORY_ORDER.filter(n => n !== NO_CATEGORY || unplaced)) {
    const el = document.createElement('button');
    el.type = 'button';
    el.className = 'chip';
    el.textContent = name;
    el.dataset.category = name;
    if (name === NO_CATEGORY) el.title = 'Instructions neither NVIDIA\'s tables nor our best-fit list place';
    el.classList.toggle('selected', state.selectedCategories.has(name));
    el.setAttribute('aria-pressed', String(state.selectedCategories.has(name)));
    lifecycle.listen(el, 'click', () => {
      if (state.selectedCategories.has(name)) {
        state.selectedCategories.delete(name);
      } else {
        state.selectedCategories.add(name);
      }
      renderSidebar();
    });
    chips.appendChild(el);
  }
  chips.appendChild(fp64);
}

function bindSearch() {
  const input = document.getElementById('opSearch');
  lifecycle.listen(input, 'input', () => {
    state.searchText = input.value;
    renderSidebar();
  });
  // Group by: NVIDIA category | HW pipeline | Alphabetical, kept in the keys core.js reads (state.groupBy).
  document.querySelectorAll('#groupBy [data-group]').forEach(button => lifecycle.listen(button, 'click', () => {
    const g = button.dataset.group;
    state.groupBy = g === 'pipe' || g === 'alpha' ? g : 'nvidia';
    lsSet('viewer.sidebarAlpha', state.groupBy === 'alpha' ? '1' : '0');
    if (state.groupBy !== 'alpha') lsSet('viewer.groupBy', state.groupBy);
    if (state.groupBy === 'pipe') forgetFailedPipes(listArch());     // a failed ask, asked again
    renderSidebar();
  }));
  // the arch's pipes are known (this list's ask or the atlas map's): drawn again if it shows HW pipeline
  lifecycle.listen(pipesArrived, 'pipes', e => { if (state.groupBy === 'pipe' && e.arch === listArch()) renderSidebar(); });
}

function bindTabs() {
  const more = document.getElementById('navMore');
  lifecycle.listen(document, 'click', e => { if (more && !more.contains(e.target)) more.open = false; });
  lifecycle.listen(more, 'keydown', e => {
    if (e.key === 'Escape') { more.open = false; more.querySelector('summary').focus(); e.stopPropagation(); }
  });
  document.querySelectorAll('#viewTabs .tab').forEach(t => {
    lifecycle.listen(t, 'focus', () => t.scrollIntoView({block: 'nearest', inline: 'nearest'}));
    lifecycle.listen(t, 'click', (e) => {
      // Modified and middle clicks open a new tab (the Encoding Lab button has none to open: the lab has no address).
      if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey)
        return;
      e.preventDefault();
      if (!viewAvailable(t.dataset.view)) {
        updateArchBanner();
        if (more) more.open = false;
        viewUnavailableNotice(t.dataset.view);
        return;
      }
      if (t.dataset.view === 'search') activate();
      else withSchema(activate);
    });
    function activate() {
      const act = tabClickAction(state.view, t.dataset.view, state.selectedOp, labTabLit());
      if (act === 'map') { openInstructionMap(); return; }
      if (act === 'stay') { if (more) more.open = false; return; }
      if (act === 'atlas') { setDetailMode('atlas'); return; }
      // A move from another view is pushed first, so Back returns to it; the lab or the atlas then takes that entry.
      if (act === 'lab') {
        if (state.view !== 'browse') { switchView('browse'); pushNav(); }
        openLabTab();
        return;
      }
      switchView(t.dataset.view);
      pushNav();
      if (labTabLit()) setDetailMode('atlas');      // the Instruction Atlas tab, though the page was left on the lab
    }
  });
}
// The Instruction Atlas tab while the atlas shows an instruction opens All instructions, and while the lab shows,
// the atlas; the Encoding Lab tab opens the lab. Any other view's tab already showing stays put.
function tabClickAction(view, tab, selectedOp, lab = false) {
  if (tab === 'lab') return lab ? 'stay' : 'lab';
  if (tab !== view) return 'switch';
  if (view === 'browse' && lab) return 'atlas';
  return view === 'browse' && selectedOp ? 'map' : 'stay';
}

function defaultVariantKey(op) {
  if (!op || !op.variants || !op.variants.length) return null;
  const cov = state.perVariantCov;
  if (!cov) return op.variants[0].key;
  let best = op.variants[0].key;
  let bestN = -1;
  for (const v of op.variants) {
    const rec = cov[v.key];
    const n = (rec && typeof rec.total === 'number') ? rec.total : 0;
    if (n > bestN) { bestN = n; best = v.key; }
  }
  return best;
}

// `push` false: the instruction takes its predecessor's place in the history.
function selectOp(name, push = true) {
  if (state.schemaIndexPending) indexSchema();
  lifecycle.advance('labOpen');
  const prevOp = state.selectedOp;
  state.selectedOp = name;
  const op = state.opList.find(o => o.name === name);
  if (!op) return;
  const page = takeAtlasWord();
  state.selectedVariant = (op.variants.some(v => v.key === page) && page) || defaultVariantKey(op) || op.variants[0].key;
  renderSidebar();
  renderDetail();
  if (state.view === 'bits') renderBitmapView();
  document.body.classList.remove('m-sidebar-open');
  if (opDrawerOpen()) refreshOpDrawerChrome();
  updateSidebarButton();
  if (name !== prevOp && push) pushNav();
  else replaceNav();
}

export { archBody, archQuery, archSwitchFailedNotice, attestHeadline, viewUnavailableNotice, bindSearch, bindTabs, fetchArchSchema, withSchema,
  defaultVariantKey, displayArch, indexSchema, initArchSwitcher, installArchManifest, isSynthKey,
  noteDegradedSearch, pollArchs, pollArchsHandOff, proofDetail, proofLabel, refreshArchUi,
  renderCategoryChips, renderEmptyState, renderHeaderStats, renderSidebar, selectOp, shortArch, switchArch,
  updateArchBanner };
