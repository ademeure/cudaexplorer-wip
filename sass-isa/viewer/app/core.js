// Shared viewer state: the page lifetime, `state`, guarded storage, per-arch caches and asset loaders.
import { cacheUnlessFailed, fetchJsonOrAbsent, fetchJsonOrNull } from './nav.js';
import { indexSchema, renderCategoryChips, renderEmptyState, renderHeaderStats, renderSidebar,
  updateArchBanner } from './arch.js';
import { renderDetail } from './detail.js';
import { axisMatrix, axisSuppressed } from './evidence.js';
import { renderCoverage } from './xray.js';
import { BEST_FIT, NVIDIA_TABLES } from './nvidia_categories.js';

// Bound once per page by mountViewer; every module reads the live binding.
let lifecycle = null, viewerLifetime = null;
function bindViewerLifetime(l) { lifecycle = viewerLifetime = l; }

const BIT_WIDTH = 128;
const IC_BITS = 105;

// Bump on each schema-visible change: busts browser JSON caches. index.html's early schema request
// (window.__viewerSchema) spells it out too, so change it there as well.
const DATA_VER = 'unified_multiarch_v1';
const FETCH_TIMEOUT_MS = 12000;

// Each instruction's category is NVIDIA's own: its heading in NVIDIA's "Blackwell and Rubin
// Instruction Set" table, else in the table of the arch's own family, else our best fit (categories/best_fit.tsv).
// The tables are generated into nvidia_categories.js by categories/gen_categories.sh. A heading drops its trailing
// " Instructions"; CATEGORY_ORDER is NVIDIA's order, Blackwell's first, and an opcode none of them place goes last.
const NO_CATEGORY = "Not in NVIDIA's tables";
const NVIDIA_FAMILIES = ['blackwell_rubin', 'hopper', 'ampere_ada', 'turing'];
const shortCategory = heading => heading.replace(/ Instructions$/, '');
const CATEGORY_ORDER = [];
const nvidiaByFamily = {};
for (const family of NVIDIA_FAMILIES) {
  const byOp = nvidiaByFamily[family] = new Map();
  for (const [heading, ops] of Object.entries(NVIDIA_TABLES[family])) {
    const name = shortCategory(heading);
    if (!CATEGORY_ORDER.includes(name)) CATEGORY_ORDER.push(name);
    for (const op of ops.split(' ')) if (!byOp.has(op)) byOp.set(op, name);
  }
}
CATEGORY_ORDER.push(NO_CATEGORY);

function archFamily(arch) {
  const sm = parseInt(String(arch || '').replace(/^sm_/, ''), 10);
  return sm >= 100 ? 'blackwell_rubin' : sm >= 90 ? 'hopper' : sm >= 80 ? 'ampere_ada' : sm >= 75 ? 'turing' : null;
}
function nvidiaCategory(op, arch) {
  const family = archFamily(arch);
  return nvidiaByFamily.blackwell_rubin.get(op) || (family && nvidiaByFamily[family].get(op))
    || (BEST_FIT[op] ? shortCategory(BEST_FIT[op]) : NO_CATEGORY);
}

const FP64_OPCODE_RE =
  /^(DADD|DMUL|DFMA|DSETP|DSET|DMNMX|DMMA|DGMMA|UTCDMMA)\b/;
// FP64 tensor families. Keep the older *GMMA spellings so cross-arch corpora light up.
const FP64_TENSOR_RE = /^(UTC[A-Z]*MMA|[HIQ]?GMMA|TCGEN05)/;
const FP64_CVT_RE = /^(F2F|F2I|I2F|F2FP|FRND)\b/;

function fp64OpcodeCandidate(name) {
  return FP64_OPCODE_RE.test(name) || FP64_TENSOR_RE.test(name) ||
         FP64_CVT_RE.test(name);
}

function fp64VariantTouch(v) {
  const name = v.base_name || '';
  if (FP64_OPCODE_RE.test(name) || FP64_TENSOR_RE.test(name)) return true;
  if (!FP64_CVT_RE.test(name)) return false;
// Require the literal F64 token: a bare "64" would also match U64/S64 integer widths.
  for (const g of v.modifier_groups || []) {
    for (const label of Object.values(g.values || {})) { if (/(?:^|[._])F64(?:$|[._])/.test(String(label))) return true; }
  }
// Some converts encode the width in ins_key (…_F64_…) instead of a modifier group.
  return /(?:^|[._])F64(?:$|[._])/.test(v.ins_key || v.key || '');
}

function opOnFp64Datapath(op) {
  if (!fp64OpcodeCandidate(op.name)) return false;
  return (op.variants || []).some(fp64VariantTouch);
}

const VARIANT_CATALOG_ROWS = '12';
// Also the .mod-cat-scroll data-rows value that style.css sizes by.
const MOD_CAT_PREVIEW_ROWS = 5;
const MX_MODS_CAP = 4;

// localStorage throws in some privacy modes: a read answers null, a write is best-effort.
function lsGet(key) { try { return localStorage.getItem(key); } catch { return null; } }
function lsSet(key, val) { try { localStorage.setItem(key, val); } catch { /* best-effort */ } }
function lsRemove(key) { try { localStorage.removeItem(key); } catch { /* best-effort */ } }

const state = {
  timing: { arch: null, op: '', statuses: [], cls: false },   // the Timing law page's filter (tla: top: tst: tcl:)
  schema: null,
  schemaDeferred: false,
  evidenceLoading: true,
  schemaIndexPending: false,
  coverage: null,
  samples: null,
  opList: [],
  selectedCategories: new Set(),
  searchText: '',
  selectedOp: null,
  selectedVariant: null,
  // The instruction on the page ({arch, op, vk, hex}): the atlas and the Encoding lab both show it, and the one on
  // screen writes it. `by`: who set bits the atlas did not; `seed`: the lab's own bits; `untouched`: no reader set them.
  // null while the view on screen has no word yet.
  insn: null,
  view: 'browse',
  // Modifier-combination tray: the token set and its population ('vk' | 'op' | 'all'); the mc: hash part.
  modcomboTray: [],
  modcomboScope: 'op',
  fp64Filter: false,
  // Set here, not in bindSearch: the boot-time renderSidebar runs first. Only an explicit '0' turns it off.
  sidebarAlpha: (() => {
    const s = lsGet('viewer.sidebarAlpha');
    return s === null ? true : s === '1';
  })(),
  // The list's groups while it is not A–Z: 'nvidia' (NVIDIA's categories, the default) or 'pipe' (each opcode's
  // pipe from GET /api/pipe_classes, asked only once this is chosen). Kept per viewer.
  groupBy: lsGet('viewer.groupBy') === 'pipe' ? 'pipe' : 'nvidia',
  // 'all' | 'any' | 'this'; 'this' degrades to 'all' on an arch without its own attestation.
  variantAttestFilter: 'all',
  hideUnusedMods: false,
  crossSmDecode: false,
  variantCatalogRows: VARIANT_CATALOG_ROWS,
  modCatMode: MOD_CAT_PREVIEW_ROWS,
  // Data-only arches have schema=null.
  arch: null,
  archPrimary: null,
  archList: [],
  witnessVks: null,
  // Certified exact-key defaults: safe to select before /api/witness rechecks, unlike samples.json.
  witnessDefaults: null,
  witnessDefaultsStatus: null,
  // the sentence a shared studio's /api/witness_defaults gives with status "off"
  witnessDefaultsOffNote: null,
  // Survives innerHTML rebuilds. The F2FP layer model starts open: it only appears where layer data exists.
  collapsedSections: new Set(['advanced-info', 'mod-value-tables', 'modcombo']),
  flagCompat: new Map(),
  flagCompatLoading: new Map(),
  attestObserved: new Map(),    // `${arch}|${op}` -> {available, tokenRows, ...}
  attestLoading: new Map(),     // `${arch}|${op}` -> in-flight fetch promise
  isaQuery: null,
  archDiffSel: null,
  archDiffTab: 'matrix',
};

const schemaCache = new Map();

async function archAssetLoad(spec, arch) {
  const cache = spec.cache;
  const key = spec.key ? spec.key(arch) : arch;
  if (cache.has(key)) return cache.get(key);
  if (spec.capability && !archCapability(spec.capability, arch)) {
    // A missing/warming manifest is not evidence that an asset is absent.
    if (!state.corpusWarming && !state.archManifestMissing) cache.set(key, null);
    return null;
  }
  const advertised = archAssetUrl(arch, spec.asset);
  let r;
  try { r = await fetchJsonOrAbsent(advertised || spec.url(arch)); }
  catch {
  if (!lifecycle.alive) return;
    return null;                          // failed, not absent: asked again on the next use
  }
  if (!lifecycle.alive) return;
  if (r && r.ok === false) r = null;      // server's JSON 404 body
  if (r && spec.bind && !spec.bind(r, arch)) r = null;
  cache.set(key, r);
  return r;
}

const rwCache = new Map();
function schemaAssetBound(data, arch, sourceKey = null) {
  const entry = archEntry(arch), sha = entry?.schema_sha256;
  return typeof sha === 'string' && /^[0-9a-f]{64}$/i.test(sha)
    && data?._meta?.arch === arch && data._meta.schema_sha256 === sha
    && (!sourceKey || (typeof entry[sourceKey] === 'string'
      && /^[0-9a-f]{64}$/i.test(entry[sourceKey]) && data._meta[sourceKey] === entry[sourceKey]));
}
function loadRw(arch) {
  if (!archEntry(arch)?.schema_sha256) return Promise.resolve(null);
  return archAssetLoad({
    cache: rwCache, capability: null, asset: 'rw_annotations',
    key: a => `${a}:${archEntry(a).schema_sha256}`,
    url: a => `schemas/${a}/rw_annotations.json`,
    bind: schemaAssetBound,
  }, arch);
}
const factoredCache = new Map();
function loadFactored(arch) {
  return archAssetLoad({
    cache: factoredCache, capability: 'factored_groups',
    asset: 'factored_groups',
    url: a => `schemas/${a}/factored_groups.json`,
    bind: (r, a) => (r._meta || {}).arch === a,
  }, arch);
}

// Matched by the group's WINDOW LIST, never by index alone, so a reordered schema regen cannot mis-pair tables.
function factoredForGroup(arch, vk, bitsList) {
  const data = factoredCache.get(arch);
  const groups = data && data.groups && vk != null ? data.groups[vk] : null;
  if (!groups || !bitsList) return null;
  const want = JSON.stringify(bitsList);
  for (const k of Object.keys(groups)) {
    const e = groups[k];
    if (e && e.verified === true && JSON.stringify(e.bits) === want) return e;
  }
  return null;
}

// Bit p of the group's PACKED value -> absolute instruction bit.
function factoredAbsBit(bitsList, pos) {
  if (!bitsList) return pos;
  let off = 0;
  for (const w of bitsList) {
    const st = w[0], ln = w[1];
    if (pos < off + ln) return st + (pos - off);
    off += ln;
  }
  return pos;
}

function factoredSubValue(cur, positions) {
  let k = 0;
  for (let p = 0; p < positions.length; p++) { k |= ((cur >>> positions[p]) & 1) << p; }
  return k >>> 0;
}

const covCache = new Map();
function loadCov(arch) {
  return archAssetLoad({
    cache: covCache, capability: 'coverage', asset: 'coverage', bind: null,
    url: a => (a === state.archPrimary ? 'coverage_by_variant.json?optional=1' : `schemas/${a}/coverage_by_variant.json?optional=1`),
  }, arch);
}
// null = endpoint failed; empty Set = loaded empty index (SYNTH folding treats these differently).
const sampleableCache = new Map();
// Keep simulated examples separate from observed variants. Bind their
// lifetime to the same architecture-specific response as the observed set.
const generatedSets = new WeakMap();
function hasGeneratedSample(key) {
  return generatedSets.get(state.witnessVks)?.has(key) === true;
}
function loadSampleable(arch) {
  let pending = sampleableCache.get(arch);
  if (pending) return pending;
  if (!archCapability('witnesses', arch)) {
    pending = Promise.resolve(null);
    sampleableCache.set(arch, pending);
    return pending;
  }
  return cacheUnlessFailed(sampleableCache, arch, fetchJsonOrAbsent(
    `api/sampleable?arch=${encodeURIComponent(arch)}`,
  ).then(lifecycle.guard(payload => {
    if (!payload?.ok || payload.arch !== arch || !Array.isArray(payload.vks)) return null;
    const observed = new Set(payload.vks);
    if (Array.isArray(payload.generated)) generatedSets.set(observed, new Set(payload.generated));
    return observed;
  })));
}
const witnessDefaultsCache = new Map();
function loadWitnessDefaults(arch) {
  let pending = witnessDefaultsCache.get(arch);
  if (pending) return pending;
  return cacheUnlessFailed(witnessDefaultsCache, arch, fetchJsonOrAbsent(
    `api/witness_defaults?arch=${encodeURIComponent(arch)}`,
  ).then(lifecycle.guard(payload => {
    if (!payload?.ok || payload.arch !== arch || !payload.defaults || typeof payload.defaults !== 'object') {
      return { defaults: null, status: payload?.status || 'unreachable' };
    }
    return {
      defaults: payload.defaults,
      status: payload.status || (Object.keys(payload.defaults).length ? 'certified' : 'unknown'),
      // a shared studio's status "off" carries its own sentence (server/witness.py api_witness_defaults);
      // any other answer keeps the shape it had
      ...(typeof payload.off_note === 'string' ? { off_note: payload.off_note } : {}),
    };
  })), { defaults: null, status: 'unreachable' });
}
// Cached per architecture: variant keys collide across schemas, so sharing coverage or samples is a correctness bug.
const archAuxCache = new Map();
const ptxCorrCache = new Map();
const tileirCache = new Map();
// Settles when the boot's first /api/archs answer is in, or failed. The correlation loaders pick their
// URL from the manifest, which at boot is often still on its way: they wait for it instead of guessing.
let archManifestFirst = Promise.resolve();
function setArchManifestFirst(p) { archManifestFirst = p; }

function archEntry(arch = state.arch) { return (state.archList || []).find(a => a.arch === arch) || null; }

const CAP_ALIASES = {
  schema: ['schema', 'browse'],
  decode: ['decode'],
  disasm: ['disasm'],
  assemble: ['assemble'],
  corpus: ['corpus_search', 'corpus', 'search'],
  ptx_lines: ['ptx'],
  ptx: ['ptx_correlation', 'ptx_sass'],
  coverage: ['coverage', 'evidence'],
  witnesses: ['witnesses', 'witness'],
  source: ['source'],
  cutile: ['tileir_correlation', 'cutile'],
};
function archCapability(name, arch = state.arch) {
  const entry = archEntry(arch);
  const caps = entry?.capabilities || entry?.features;
  const aliases = CAP_ALIASES[name] || [name];
  if (caps) {
    for (const key of aliases) { if (Object.prototype.hasOwnProperty.call(caps, key)) return !!caps[key]; }
    return false;
  }
  // Legacy /api/archs listed schemas only: keep schema functionality, never infer corpus/evidence parity for a sibling.
  if (name === 'schema' || name === 'decode' || name === 'disasm' || name === 'assemble')
    return !!(entry?.url || entry?.schema_url || arch === state.archPrimary);
  if (name === 'corpus' || name === 'ptx' || name === 'coverage'
      || name === 'witnesses' || name === 'variant_sample' || name === 'source')
    return arch === state.archPrimary;
  if (name === 'cutile') return arch === state.archPrimary;
  return false;
}

const VIEW_CAPABILITY = {
  browse: 'schema',
  lab: 'schema',                // the Encoding Lab tab: the lab on the browse view
  bits: 'schema',
  disasm: 'disasm',
  search: 'corpus',
  ptx: 'ptx',
  cutile: 'cutile',
  isa: 'schema',
  xray: 'decode',
};
// Views that need the full viewer's encoding tables, so a reference-only viewer cannot show them.
const FULL_VIEWER_VIEWS = ['lab', 'disasm', 'xray', 'bits'];

const xrayState = {
  bound: false,        // one-time event binding done
  arch: null,          // arch the current explain data was fetched under
  hex: null,           // current 32-hex ic (bit-editor order, no 0x)
  data: null,          // /api/explain payload for hex
  mountedVk: null,     // variant the composed bit editor is mounted for
  origin: null,        // pinned original { hex, vk, text }
  history: [],         // visited hexes this session (origin first)
  pendingHex: null,    // hash-supplied ic awaiting the next init
  asked: null,         // hash-supplied ic whose explain has not landed; the address keeps it meanwhile
  oracle: false,       // &oracle=1 adjudication rides every explain (sticky)
};
function viewAvailable(view, arch = state.arch) {
  // Decode uses the local instruction tables. The nvdisasm capability stays off.
  if (state.localAssembly && view === 'disasm') return archCapability('decode', arch);
  if (state.referenceOnly && FULL_VIEWER_VIEWS.includes(view)) return false;
  const cap = VIEW_CAPABILITY[view];
  return !cap || archCapability(cap, arch);
}
function bestViewForArch(arch = state.arch) {
  for (const view of ['search', 'browse', 'ptx', 'disasm', 'coverage'])
    if (viewAvailable(view, arch)) return view;
  return 'search';
}

function archAssetUrl(arch, key, legacyName = null) {
  const entry = archEntry(arch);
  const assets = entry?.assets || entry?.urls || {};
// Older backends advertised root-absolute paths; rebase them onto this mount so a reverse proxy does not escape it.
  const mounted = url => typeof url === 'string' && url.startsWith('/')
    && !url.startsWith('//') ? url.slice(1) : url;
  if (assets[key]) return mounted(assets[key]);
  if (key === 'schema' && (entry?.schema_url || entry?.url))
    return mounted(entry.schema_url || entry.url);
  if (arch === state.archPrimary && legacyName) return legacyName;
  return null;
}

const AUX_SOURCES = { coverage_rollup: 'coverage_sha256',
  modifier_names: 'attestation_sha256', unverified: 'attestation_sha256' };
function loadArchAux(arch) {
  const entry = archEntry(arch);
  const identity = [entry?.schema_sha256, entry?.coverage_sha256,
    entry?.attestation_sha256, ...Object.keys(AUX_SOURCES).map(
      key => archCapability(key, arch))].join(':');
  const cached = archAuxCache.get(arch);
  if (cached && cached.identity === identity) return cached.pending;
  const get = (key, legacy) => {
    const sourceKey = AUX_SOURCES[key];
    if (sourceKey && !archCapability(key, arch)) return Promise.resolve(null);
    const url = archAssetUrl(arch, key, legacy);
    return url ? fetchJsonOrNull(url).then(lifecycle.guard(data => !sourceKey
      || (archCapability(key, arch) && schemaAssetBound(data, arch, sourceKey))
      ? data : null)) : Promise.resolve(null);
  };
  const pending = Promise.all([
    get('coverage_rollup', 'coverage.json'),
    get('samples', 'samples.json'),
    get('descriptions', 'descriptions.json'),
    get('modifier_names', 'modifier_names.json'),
    get('unverified', 'unverified.json'),
    fetchJsonOrNull(`/api/modifier_order?arch=${encodeURIComponent(arch)}`),
  ]).then(lifecycle.guard(([coverage, samples, descriptions, modNames,
            unverified, modifierOrder]) => ({
    coverage,
    samples,
    descriptions,
    modNames,
    unverified,
    modOrder: modifierOrder?.global || modifierOrder || {},
  })));
  archAuxCache.set(arch, { identity, pending });
  return pending;
}

async function hydrateBootEvidence(arch, schema, manifest) {
  const attestMatrix = fetchJsonOrNull('api/attest_matrix');
  await manifest;
  if (!lifecycle.alive) return;
  const [aux, cov, witnessVks, defaults, attest] = await Promise.all([
    loadArchAux(arch), loadCov(arch), loadSampleable(arch),
    loadWitnessDefaults(arch), attestMatrix,
    state.arch === arch && state.selectedOp ? loadFactored(arch) : null,
  ]);
  if (!lifecycle.alive) return;
  state.attestMatrix = axisMatrix(attest);
  state.attestSuppressed = axisSuppressed(attest);
  if (state.arch === arch && state.schema === schema) {
    Object.assign(state, aux, { perVariantCov: cov, witnessVks,
      witnessDefaults: defaults.defaults, witnessDefaultsStatus: defaults.status,
      witnessDefaultsOffNote: defaults.off_note || null });
    document.getElementById('detailBitlayout')?._adoptReadyDefault?.();
  }
  state.evidenceLoading = false;
  // Folding changes the catalog's variant identities: defer it while a reader edits that catalog.
  state.schemaIndexPending = true;
  if (!state.selectedOp) { indexSchema(); renderEmptyState(); }
  renderHeaderStats(); renderSidebar(); renderCategoryChips(); renderCoverage();
  updateArchBanner();
  if (state.selectedOp) renderDetail(true);
  document.getElementById('bootLoadingNote')?.remove();
}

// index.html started this request with the page; one boot adopts it, later polls ask anew.
function earlyArchs() {
  const early = window.__viewerArchs;
  window.__viewerArchs = null;
  return early && typeof early.then === 'function'
    ? Promise.resolve(early).catch(lifecycle.guard(() => null)) : fetchJsonOrNull('api/archs');
}

// KernelScope publishes its SASS arch in this origin's storage (isa_links.js publishArch). A bare load
// opens on it; any fragment wins, and an arch the manifest lacks is dropped.
const KSCOPE_ARCH_KEY = 'kg.kernelscope.arch';
function kernelScopeArchHint(hash = location.hash) {
  if (String(hash || '').replace(/^#/, '')) return null;
  const arch = String(lsGet(KSCOPE_ARCH_KEY) || '').trim().toLowerCase();
  return /^sm_[0-9]+[a-z]?$/.test(arch) && arch !== state.archPrimary ? arch : null;
}
function applyKernelScopeArchHint() {
  const arch = kernelScopeArchHint();
  if (!arch) return;
  const hash = '#arch:' + arch;
  // Parked like a deep link to a not-yet-known arch; any reader navigation drops it (dropArchHint).
  if (state.archManifestMissing) state.pendingArchHash = { arch, hash, hint: true };
  else if (state.archList.some(a => a.arch === arch)) history.replaceState(null, '', hash);
}

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;') .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

// A shared studio (VIEWER_SHARED) keeps nvdisasm and the Followed-by search off. A route it keeps off answers
// {ok: false, off: true, error: <sentence>}, and an answer it gives without its nvdisasm part carries the
// sentence as off_note. This is that sentence, which the page shows as plain text and never as an error, or
// null for any other answer.
function offSentence(d) {
  if (!d) return null;
  const s = d.off === true ? d.error : d.off_note;
  return typeof s === 'string' ? s : null;
}

// Mirror of the decoders' `_SUPPRESSED_MOD_VALUES` (tools/schema_decode.py, decoder.rs).
const PLACEHOLDER_TOKEN_RE = /^(INVALID\d*|UNKNOWN\d*|\?+.*)$/;
function isPlaceholderToken(tok) { return PLACEHOLDER_TOKEN_RE.test(tok); }
// 'full' all placeholders, 'part' some (ARRIVE.???0), '' fully real.
function placeholderKind(val) {
  if (val == null || val === '') return '';
  const parts = String(val).split('.');
  const n = parts.filter(isPlaceholderToken).length;
  return n === 0 ? '' : (n === parts.length ? 'full' : 'part');
}

export { bindViewerLifetime, BIT_WIDTH, CATEGORY_ORDER, DATA_VER, FETCH_TIMEOUT_MS, FULL_VIEWER_VIEWS, IC_BITS, MOD_CAT_PREVIEW_ROWS, MX_MODS_CAP,
  NO_CATEGORY, nvidiaCategory,
  VARIANT_CATALOG_ROWS, VIEW_CAPABILITY, applyKernelScopeArchHint, archAssetUrl, archCapability, archEntry,
  archManifestFirst, bestViewForArch, earlyArchs, escapeHtml, factoredAbsBit, factoredCache,
  factoredForGroup, factoredSubValue, hasGeneratedSample, hydrateBootEvidence, isPlaceholderToken, lifecycle, loadArchAux,
  loadCov, loadFactored, loadRw, loadSampleable, loadWitnessDefaults, lsGet, lsRemove, lsSet,
  offSentence, opOnFp64Datapath, placeholderKind, ptxCorrCache, sampleableCache, schemaCache, setArchManifestFirst, state,
  tileirCache, viewAvailable, viewerLifetime, witnessDefaultsCache, xrayState };
