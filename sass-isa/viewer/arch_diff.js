'use strict';
const $ = id => document.getElementById(id);
/* Element factory and the shared "show more" button: the page builds the same
   createElement + className + textContent triple, and the same .ghost button, in a
   dozen places. showMore() also clears its host; moreBtn() only appends. */
const mk = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
function moreBtn(host, label, onClick) {
  const b = mk('button', 'ghost', label);
  b.addEventListener('click', onClick);
  host.appendChild(b);
}
function showMore(hostId, label, onClick) {
  const host = $(hostId);
  host.innerHTML = '';
  if (label) moreBtn(host, label, onClick);
}
const state = {
  archList: [],                 // /api/archs entries
  schemas: new Map(),           // arch -> parsed schema
  derived: new Map(),           // arch -> deriveArch() result
  failed: new Map(),            // arch -> error string
  matrix: null,                 // current comparison result (see VOCAB for the
  order: [],                    //   three vocabulary buckets)
  matrixLimit: 500,
  emphArch: null,               // ?b= emphasis SM (deep-link affordances)
  archSelSource: 'default',     // where the boot selection came from
                                // ('url' | 'stored' | 'default')
  fetching: new Set(),          // schema fetches in flight (dedupe)
  showRsv: false,               // reserved vocab rows hidden by default
  showChains: true,             // combinations shown by default (real spellings)
  showReprChains: false,        // representation-only combination rows hidden by default
  showAllMods: false,           // 'show ALL modifiers': full union, not only differing
  attestMatrix: null,           // /api/attest_matrix payload (fetched lazily)
  attestLoaded: false, attestLimit: 300,
  attestSort: { col: 'real', dir: -1 }, // clickable attestation headers
  attestLookup: new Map(),      // arch -> {srcKeyToBase, hasBase} from its schema
  pairRoute: null,              // [olderArch, newerArch] when exactly 2 SMs compared
  xarchVerdicts: null,          // oracle-confirmed meaning of absent matrix cells
  xarchAdj: null,               // /api/xarch_adjudication index (combinations, opcode ids)
  pairFilter: '',               // A/B-only opcode delta filter
  pairFilterKey: '',            // preserves an explicit filter while the same pair rerenders
  modifierWitnesses: new Map(), // exact token witness certification results
  modifierWitnessQueue: new Map(),
  modifierWitnessTimer: null,
  modifierWitnessShown: new Map(), // claim key -> painted verdict kind
  modifierXarch: null,          // published cross-arch evidence artifact (indexed)
  modifierXarchLoaded: false,   // lazy one-shot fetch guard
};

/* The three vocabulary buckets run ONE render path, so each keeps its whole state
   here instead of a triplicated set of state.* names. `field` is the deriveArch
   map computeVocabDiff reads; tbl/more name its markup; `linked` says whether its
   tokens may become oracle-certified witness links. */
const VOCAB = new Map([
  ['vocab',  ['vocab-tbl',         'vocab',        'token',        true]],
  ['chains', ['vocab-chains-tbl',  'vocabChains',  'combination',  false]],
  ['rsv',    ['vocab-rsv-tbl',     'vocabRsv',     'token',        false]],
].map(([key, [tbl, field, noun, linked]]) => [key, {
  tbl, more: tbl.replace(/-tbl$/, '-more'), field, noun, linked,
  diff: null,                   // rows that differ across the selected arches
  all: null,                    // lazy full-union cache ('show ALL modifiers')
  limit: 400,
  open: { all: false, set: new Set() },   // expansion: all flag + exception set
  groups: null,                 // last render's instruction -> rows map, for toggles
  gen: 0,                       // cancels a superseded chunked append
  busy: false,                  // an append is still in flight
}]));

const WITNESS_TITLE = new Map([
  ['verified', (v, token, arch, tip) =>
    `${token} · oracle-verified ${arch} bits ${v.proof.ic_hex} · ` +
    `schema and nvdisasm: ${v.proof.oracle_sass}` +
    (v.source === 'published' ? ' · published evidence artifact' : '') + tip],
  ['disputed', (v, token, arch, tip) =>
    `${token} · evidence sources DISAGREE: ` +
    `${v.source === 'live' ? 'live certification' : 'the published artifact'} ` +
    `holds a witness (bits ${v.proof.ic_hex}), the other records this claim ` +
    `unproven — ${v.status}: ${v.errorClass}` + tip],
  ['unproven', v =>
    `${v.token} · UNPROVEN — ${v.status}: ${v.errorClass} · the ` +
    `published cross-arch evidence artifact carries this claim WITHOUT a publishable ` +
    `witness: it is a schema claim, not a proven architecture difference` +
    (v.link ? ` · click: inspect counterexample bits ${v.link.ic_hex}` : '')],
  ['unverified', v =>
    `${v.token} is schema-declared but has no publishable cross-SM witness: ` +
    (v.failed.error || 'inconclusive') +
    (v.link ? ` · click: inspect counterexample bits ${v.link.ic_hex}` : '')],
]);

/* One presentation verdict for a token link, from the published artifact row (null
   when none covers it) and the live certification result (null while in flight):
   'pending' nothing known yet, and the four WITNESS_TITLE kinds. */
function applyModifierWitness(el, result, arch, op, token, absent) {
  const cohort = absent || [];
  const published = modifierXarchLookup(state.modifierXarch, arch, op, token, cohort);
  // An off answer (a shared studio keeps nvdisasm off) is no live evidence either way.
  const off = result && result.off === true;
  const verdict = classifyModifierEvidence(published, off ? null : result);
  const row = el.closest('tr');
  // Repaintable: the artifact can land after rows are painted, so every state this
  // function can set is cleared first.
  el.classList.remove('witness-pending', 'witness-verified', 'witness-unverified',
                      'witness-unproven', 'witness-disputed', 'witness-renders-as', 'witness-off');
  if (row) row.classList.remove('witness-row-verified', 'witness-row-unverified',
                                'witness-row-unproven');
  el.removeAttribute('href');
  // A shared studio keeps nvdisasm off, so no live witness was certified: the claim is not checked, never
  // rejected. A published row, when one covers the claim, still decides.
  if (off && !published) {
    el.classList.add('witness-off');
    el.title = `${token} · not checked: ${result.error}`;
    updateModifierWitnessCounter();
    return;
  }
  if (verdict.kind === 'pending') { el.classList.add('witness-pending'); return; }
  state.modifierWitnessShown.set(modifierWitnessKey(arch, op, token, cohort), verdict.kind);
  if (verdict.link) {
    // A failed claim still carries the most useful debugging link: the exact
    // counterexample bits. The styling, not the presence of a link, is what
    // separates a certified difference from a claim.
    el.target = '_top';
    el.href = viewerOpcodeHref(arch, op, verdict.link.vk, verdict.link.ic_hex);
  }
  const rendersTip = verdict.rendersAs.length
    ? ' · ABSENT UNDER THIS NAME ONLY: the identical bits render as '
      + verdict.rendersAs.map(r => `${r.rendersAs} on ${r.arch}`).join(', ')
      + ' — the vocabulary difference is scoped to this instruction, not to the ISA'
    : '';
  // kind + evidence source pick one presentation; 'unproven' from LIVE certification
  // is the pre-artifact 'unverified' state. rendersAs is non-empty only for the two
  // proof-backed kinds, so its guard and rendersTip apply unconditionally.
  const K = verdict.kind === 'unproven' && verdict.source !== 'published'
    ? 'unverified' : verdict.kind;
  el.classList.add('witness-' + K);
  if (verdict.rendersAs.length) el.classList.add('witness-renders-as');
  el.title = WITNESS_TITLE.get(K)({ ...verdict, token }, token, arch, rendersTip);
  if (row) row.classList.add(K === 'verified' ? 'witness-row-verified'
    : K === 'unverified' ? 'witness-row-unverified' : 'witness-row-unproven');
  updateModifierWitnessCounter();
}
function updateModifierWitnessCounter() {
  const el = $('modifier-witness-counter');
  if (!el) return;
  // notChecked: claims a shared studio could not check, because it keeps nvdisasm off.
  let verified = 0, rejected = 0, notChecked = 0;
  for (const result of state.modifierWitnesses.values())
    result?.off === true ? notChecked++ : result?.status === 'verified' ? verified++ : rejected++;
  const pending = state.modifierWitnessQueue.size;
  const live = ` · witnesses: ${verified} verified · ${rejected} rejected` +
    (notChecked ? ` · ${notChecked} not checked` : '') +
    (pending ? ` · ${pending} pending` : '');
  const store = state.modifierXarch;
  if (!store) { el.textContent = live; return; }   // no artifact ⇒ exactly as before
  // With the artifact loaded the summary names the UNPROVEN population over the
  // whole inventory, not the painted rows.
  let shownUnproven = 0;
  for (const kind of state.modifierWitnessShown.values())
    if (kind === 'unproven' || kind === 'disputed') shownUnproven++;
  const c = store.counts;
  el.innerHTML = esc(live) +
    ` · <span class="wit-verified">published evidence: ` +
    `${c.verified.toLocaleString()}/${c.claims.toLocaleString()} claims verified</span>` +
    ` · <span class="wit-unproven" title="Claims in the published evidence artifact ` +
    `without a publishable cross-SM witness (${c.rejected.toLocaleString()} ` +
    `rejected, ${c.inconclusive.toLocaleString()} inconclusive). Their rows show ` +
    `in amber, never hidden.">${c.unproven.toLocaleString()} unproven ⚠</span>` +
    (shownUnproven ? ` <span class="wit-unproven">(${shownUnproven} on screen)</span>` : '') +
    (store.incomplete
      ? ` · <span class="wit-incomplete" title="${esc(
          'The artifact is published as incomplete (_meta.status = incomplete): '
          + 'a claim missing from it is not evidence about that claim'
          + (store.publication?.mode ? ` · mode ${store.publication.mode}` : '')
          + (store.publication?.authorized ? ` · authorized: ${store.publication.authorized}` : ''))
        }">artifact labeled INCOMPLETE${store.publication?.mode
          ? ` (${esc(store.publication.mode)})` : ''}</span>`
      : '') +
    (store.mismatch
      ? ` · <span class="wit-unproven" title="${esc(
          'the server envelope declares ' + store.counts.claims + ' claims ('
          + store.counts.verified + ' verified, ' + store.counts.unproven
          + ' unproven) but this page received ' + store.seen.claims + ' rows ('
          + store.seen.verified + ' verified, '
          + (store.seen.rejected + store.seen.inconclusive)
          + ' unproven) — the difference is undelivered evidence, not absent claims')
        }">envelope/rows disagree ⚠</span>`
      : '');
}
function armModifierWitness(el, arch, op, token, absent) {
  const key = modifierWitnessKey(arch, op, token, absent);
  const cached = state.modifierWitnesses.get(key);
  // The published artifact is publication-time proof over the COMPLETE claim
  // inventory, so when it covers this claim there is nothing to ask the server.
  const published = modifierXarchLookup(state.modifierXarch, arch, op, token, absent);
  if (cached || published) {
    applyModifierWitness(el, cached || null, arch, op, token, absent);
    return;
  }
  el.classList.add('witness-pending');
  el.title = `${token} · certifying an exact ${arch} nvdisasm witness…`;
  let pending = state.modifierWitnessQueue.get(key);
  if (!pending) {
    const sources = state.derived.get(arch)?.opcodes.get(op)?.tokenSources.get(token) || [];
    pending = { key, arch, op, token, absent, sources: sources.slice(0, MAX_WITNESS_SOURCES), elements: [] };
    state.modifierWitnessQueue.set(key, pending);
  }
  pending.elements.push(el);
  if (!state.modifierWitnessTimer)
    state.modifierWitnessTimer = setTimeout(flushModifierWitnesses, 0);
}
async function flushModifierWitnesses() {
  state.modifierWitnessTimer = null;
  const pending = [...state.modifierWitnessQueue.values()].slice(0, 256);
  pending.forEach(p => state.modifierWitnessQueue.delete(p.key));
  if (!pending.length) return;
  let results;
  try {
    const response = await fetch('api/modifier_witness', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ claims: pending.map(p => ({
        arch: p.arch, op: p.op, token: p.token, absent_archs: p.absent,
        sources: p.sources,
      })) }),
    });
    const payload = await response.json();
    if (!payload.ok) throw new Error(payload.error || 'certification failed');
    results = payload.results;
  } catch (error) {
    results = pending.map(() => ({ status: 'inconclusive', error: String(error) }));
  }
  pending.forEach((p, i) => {
    const result = results[i] || { status: 'inconclusive', error: 'missing result' };
    state.modifierWitnesses.set(p.key, result);
    p.elements.forEach(el =>
      applyModifierWitness(el, result, p.arch, p.op, p.token, p.absent));
  });
  if (state.modifierWitnessQueue.size && !state.modifierWitnessTimer)
    state.modifierWitnessTimer = setTimeout(flushModifierWitnesses, 0);
}

/* The artifact is fetched lazily, so rows may already be painted when it lands —
   repaint every armed token link. In-flight claims repaint themselves. */
function refreshModifierWitnessMarks() {
  for (const el of document.querySelectorAll(
      'a[data-modifier-witness][data-witness-armed]')) {
    let absent = [];
    try { absent = JSON.parse(el.dataset.witnessAbsent || '[]'); }
    catch (_e) { continue; }
    const key = modifierWitnessKey(el.dataset.witnessArch, el.dataset.witnessOp,
                                   el.dataset.witnessToken, absent);
    if (state.modifierWitnessQueue.has(key)) continue;
    applyModifierWitness(el, state.modifierWitnesses.get(key) || null,
                         el.dataset.witnessArch, el.dataset.witnessOp,
                         el.dataset.witnessToken, absent);
  }
  updateModifierWitnessCounter();
}

/* Lazy one-shot load on first vocabulary render. A missing artifact leaves
   state.modifierXarch null and every consumer falls back to live certification. */
async function ensureModifierXarch() {
  if (state.modifierXarchLoaded) return;
  state.modifierXarchLoaded = true;
  try {
    const r = await fetch('api/modifier_xarch_evidence');
    const d = await r.json();
    if (d && d.available && Array.isArray(d.claims))
      state.modifierXarch = modifierXarchIndex(d);
  } catch (_e) { /* live certification covers a missing artifact */ }
  if (state.modifierXarch) refreshModifierWitnessMarks();
}

function fatal(html) {
  const p = $('error-panel');
  p.style.display = 'block';
  p.innerHTML = html;
}

/* The multi-way checkbox list is the ONLY selector. With exactly 2 SMs selected the
   delta direction is fixed: baseline = the numerically smaller SM (suffix letters
   break ties lexically, sortArchsOldestFirst), so "added" = new in the newer SM.
   ?b= only pins which SM gets the "current" emphasis on deep links. */
function emphasisArch() {
  const e = state.emphArch;
  if (e && state.order.includes(e)) return e;
  return state.order.length ? state.order[state.order.length - 1] : null;
}
/* The user's own SM choice, remembered across visits. Only an explicit choice is
   written — the default trio never writes, so "never chose" stays true until the
   user really chooses. Storage can throw (private mode); a failure just means the
   default applies. */
const ARCH_SEL_KEY = 'archdiff.sel.v1';
function readStoredArchSel() {
  try {
    const raw = localStorage.getItem(ARCH_SEL_KEY);
    if (raw === null) return null;
    const val = JSON.parse(raw);
    return Array.isArray(val) ? val.filter(a => typeof a === 'string') : null;
  } catch (_e) { return null; }
}
function writeStoredArchSel(sel) {
  try { localStorage.setItem(ARCH_SEL_KEY, JSON.stringify(sel)); } catch (_e) { /* no memory, keep going */ }
}
function persistDiffState() {
  const u = new URL(location.href);
  // While the selection is the untouched default, keep the URL bare: a ?sel=
  // written at boot would come back as an explicit choice and pin it forever.
  if (state.archSelSource === 'default') u.searchParams.delete('sel');
  else u.searchParams.set('sel', selectedArchs().join(','));
  const tab = document.querySelector('.tab.active')?.dataset.tab || 'matrix';
  if (tab === 'matrix') u.searchParams.delete('tab');
  else u.searchParams.set('tab', tab);
  u.searchParams.delete('a');   // legacy pair param — folded into sel at init
  history.replaceState(null, '', u.pathname + u.search + u.hash);
  if (window.parent !== window) {
    // Same rule for the embedding app: report NO selection while it is the
    // untouched default, so app.js does not remount the frame with a ?sel=.
    window.parent.postMessage({
      type: 'archdiff-state-v1',
      sel: state.archSelSource === 'default' ? null : selectedArchs(), tab,
    }, location.origin);
  }
}
function syncPairFilterButtons() {
  document.querySelectorAll('[data-delta]').forEach(button => {
    const active = button.dataset.delta === state.pairFilter;
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
  });
}
function resetPairFilter() {
  state.pairFilter = '';
  state.pairFilterKey = '';
  syncPairFilterButtons();
}

async function init() {
  let data;
  try {
    const r = await fetch('api/archs');
    if (!r.ok) throw new Error('HTTP ' + r.status);
    data = await r.json();
    if (!data.ok || !Array.isArray(data.archs)) throw new Error('bad payload');
  } catch (e) {
    $('ctl-note').textContent = '';
    fatal(`<b>Could not reach /api/archs</b> (${esc(e.message)}). This page needs the
           viewer server — run <code>viewer/serve.py</code> and open it via
           <code>http://…/arch_diff.html</code>; it cannot work from <code>file://</code>.`);
    return;
  }
  state.archList = data.archs;
  try {
    const vr = await fetch('api/xarch_verdicts');
    const v = vr.ok ? await vr.json() : null;
    if (v && v.available && v.mnemonics) state.xarchVerdicts = v;
  } catch (_e) { /* explicit "unprobed" badges cover a missing artifact */ }
  try {
    const ar = await fetch('api/xarch_adjudication');
    if (ar.ok) state.xarchAdj = indexAdjudication(await ar.json());
  } catch (_e) { /* rows stay 'unverified' — never hidden — without it */ }
  const schemaEntries = data.archs.filter(hasSchema);
  const params = new URLSearchParams(location.search);
  // ?b= (from app.js initArchDiffPane) pins the emphasis SM; legacy ?a=/?b= pair
  // links fold into the selection set; ?sel= restores an explicit selection.
  state.emphArch = params.get('b') || null;
  const initialTab = ['matrix', 'vocab', 'attest'].includes(params.get('tab'))
    ? params.get('tab') : 'matrix';
  document.querySelectorAll('.tab').forEach(t =>
    t.classList.toggle('active', t.dataset.tab === initialTab));
  // ?sel= (even empty) is authoritative — ?b= is only the emphasis param and must
  // not resurrect an unchecked arch. Then a legacy pair, the stored choice, the
  // default trio.
  const pick = initialArchSelection(
    { sel: params.has('sel') ? params.get('sel') : null,
      a: params.get('a'), b: params.get('b') },
    schemaEntries.map(e => e.arch), readStoredArchSel());
  const want = new Set(pick.archs);
  state.archSelSource = pick.source;
  const box = $('arch-boxes');
  // Bulk select/deselect at the very left. Clear never clears the rendered
  // comparison — recompare() keeps it with a warn.
  for (const [txt, title, on] of [
      ['Show All', '', true],
      ['Clear', 'Deselect all. The current comparison stays until two or more SMs are selected again.', false]]) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'ghost mini'; b.textContent = txt;
    if (title) b.title = title;
    b.addEventListener('click', () => setAllArchs(on));
    box.appendChild(b);
  }
  for (const a of data.archs) {
    const schema = hasSchema(a);
    const lab = mk('label', 'arch-check' + (schema ? '' : ' data-only'));
    // Proof tier lives in the tooltip: a per-chip pill plus '✓ loaded' text made
    // 10 SMs unreadably wide.
    lab.title = schema ? a.arch : "Searchable data only";
    lab.innerHTML = `<input type="checkbox"${schema && want.has(a.arch) ? ' checked' : ''}${schema ? '' : ' disabled'} data-arch="${esc(a.arch)}">` +
      `${esc(a.arch)}${a.primary ? ' <span class="primary-tag">primary</span>' : ''}` +
      `<span class="st" data-st="${esc(a.arch)}"></span>`;
    box.appendChild(lab);
    lab.querySelector('input').addEventListener('change', e => onToggle(e.target));
  }
  persistDiffState();
  // Nothing is stored at boot: writing the boot set back would turn the DEFAULT
  // into a "user choice" on the first reload. Only a real toggle writes the store.
  if (selectedArchs().length >= 2) {
    $('ctl-note').textContent = `loading ${selectedArchs().length} schemas…`;
    loadAndCompare();
  } else {
    recompare();
  }
}

function selectedArchs() {
  return [...document.querySelectorAll('#arch-boxes input:checked')]
    .map(i => i.dataset.arch);
}
function setStatus(arch, text, cls) {
  const el = document.querySelector(`[data-st="${arch}"]`);
  if (el) { el.textContent = text; el.className = 'st' + (cls ? ' ' + cls : ''); }
}

async function fetchSchema(entry) {
  const url = entry?.schema_url || entry?.url || entry?.assets?.schema;
  if (!url) throw new Error('no sanctioned schema published');
  // A root-absolute URL from an older backend escapes a reverse-proxy mount such
  // as /<secret>/viewer/. All viewer assets are siblings of this page, so rebase
  // same-origin root paths onto the current mount.
  const mountedUrl = url.startsWith('/') && !url.startsWith('//')
    ? url.slice(1) : url;
  // The slim projection first: serve.py's arch_diff_projection is exactly what
  // deriveArch reads (identity + modifier vocabulary, value tables reduced to one
  // key per distinct value string), built from THE schema the server decodes with
  // and bound to its bytes. Much smaller and much faster to walk. A server that
  // predates it answers 404 and the full schema path below still works.
  const slimUrl = mountedUrl.replace(/schema\.json$/, 'schema.diff.json');
  if (slimUrl !== mountedUrl) {
    const r = await fetch(slimUrl, { cache: 'no-store' });
    // The projection arrives gzipped, so a byte counter would measure decompressed
    // bytes against a compressed Content-Length. Name the PHASE instead.
    if (r.ok) { setStatus(entry.arch, 'read'); return await r.json(); }
    if (r.status !== 404) throw new Error('HTTP ' + r.status);
  }
  // A comparison tab can outlive a viewer deployment: force revalidation so a
  // deliberate refresh cannot keep an older schema from the HTTP cache.
  const resp = await fetch(mountedUrl, { cache: 'no-store' });
  if (!resp.ok) throw new Error('HTTP ' + resp.status);
  // Stream so we can show progress against the known raw byte size.
  let text;
  if (resp.body && entry.bytes) {
    const reader = resp.body.getReader();
    const chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      setStatus(entry.arch, Math.min(99, Math.round(100 * got / entry.bytes)) + '%');
    }
    const buf = new Uint8Array(got); let off = 0;
    for (const c of chunks) { buf.set(c, off); off += c.length; }
    text = new TextDecoder().decode(buf);
  } else {
    text = await resp.text();
  }
  return JSON.parse(text);
}

async function loadAndCompare() {
  const sel = selectedArchs();
  state.modifierWitnesses.clear();
  state.modifierWitnessQueue.clear();
  if (state.modifierWitnessTimer) clearTimeout(state.modifierWitnessTimer);
  state.modifierWitnessTimer = null;
  const toFetch = sel.filter(a => !state.schemas.has(a) && !state.fetching.has(a));
  toFetch.forEach(a => state.fetching.add(a));
  await Promise.all(toFetch.map(async arch => {
    const entry = state.archList.find(e => e.arch === arch);
    // Fail closed: a failed refresh must not leave a stale derived entry looking
    // like the currently served schema.
    state.schemas.delete(arch);
    state.derived.delete(arch);
    state.failed.delete(arch);
    if (!entry || !(entry.schema_url || entry.url || entry.assets?.schema)) {
      state.failed.set(arch, 'no sanctioned schema published');
      setStatus(arch, '✗', 'err');
      state.fetching.delete(arch);
      return;
    }
    try {
      setStatus(arch, 'load');
      const schema = await fetchSchema(entry);
      state.schemas.set(arch, schema);
      // deriveArch blocks the main thread on a legacy SM. Yield one frame first so
      // the 'derive' word and the running count actually paint.
      setStatus(arch, 'derive');
      updateLoadNote();
      // Two frames: the first schedules the paint, the second lands after it.
      await new Promise(r => requestAnimationFrame(
        () => requestAnimationFrame(() => setTimeout(r, 0))));
      state.derived.set(arch, deriveArch(schema, arch));
      state.failed.delete(arch);
      setStatus(arch, '', 'ok');    // empty .st collapses — chip stays compact
    } catch (e) {
      state.failed.set(arch, e.message);
      setStatus(arch, '✗', 'err');
    }
    state.fetching.delete(arch);
    updateLoadNote();
  }));
  recompare();
}

/* Running count while schemas load: the comparison cannot render until they are
   all in, so this is the only thing that moves. */
function updateLoadNote() {
  const sel = selectedArchs();
  const pending = sel.filter(a => state.fetching.has(a));
  if (!pending.length) return;
  const note = $('ctl-note');
  note.className = '';
  note.textContent = `loading schemas… ${sel.length - pending.length}/${sel.length} ready`;
}

function onToggle(input) {
  // Checkbox toggles are the whole interaction: auto-fetch anything newly selected
  // (only once 2+ are selected), else re-compare from the cache. Re-checking an
  // arch whose fetch FAILED is an explicit retry.
  if (input && input.checked && state.failed.has(input.dataset.arch))
    state.failed.delete(input.dataset.arch);
  onSelectionChange();
}
/* Clear deliberately leaves the rendered comparison alone — recompare()'s
   <2-ready path keeps state.order and only warns. */
function setAllArchs(on) {
  document.querySelectorAll('#arch-boxes input[data-arch]').forEach(i => {
    if (i.disabled) return;
    i.checked = on;
    if (on) state.failed.delete(i.dataset.arch);   // bulk re-check retries failures
  });
  onSelectionChange();
}
function onSelectionChange() {
  // Every caller is a real user action, so this is the choice the next visit boots
  // with. Mark the source BEFORE persisting: that is what puts ?sel= in the URL.
  state.archSelSource = 'stored';
  writeStoredArchSel(selectedArchs());
  persistDiffState();
  const sel = selectedArchs();
  const missing = sel.filter(a => !state.schemas.has(a) && !state.failed.has(a));
  if (sel.length >= 2 && missing.length) {
    const note = $('ctl-note');
    note.className = '';
    note.textContent = `fetching ${missing.join(', ')}…`;
    loadAndCompare();
  } else {
    recompare();
  }
}

function recompare() {
  const sel = selectedArchs();
  const ready = sel.filter(a => state.derived.has(a));
  const pending = sel.filter(a => !state.derived.has(a) && !state.failed.has(a));
  const failed = sel.filter(a => state.failed.has(a));

  const fn = $('fetch-notes');
  if (failed.length) {
    fn.style.display = 'block';
    fn.textContent = 'Excluded (fetch failed): ' +
      failed.map(a => `${a} — ${state.failed.get(a)}`).join(' · ');
  } else fn.style.display = 'none';

  const note = $('ctl-note');
  // Fewer than 2 comparable SMs: keep whatever is rendered UNTOUCHED and warn
  // inline — the comparison only updates while 2+ SMs are selected.
  if (ready.length < 2) {
    const kept = state.order.length >= 2;
    // A viewer that holds one SM (an offline download) has nothing to select, so asking for two would be a dead end.
    const held = state.archList.filter(hasSchema).map(e => e.arch);
    note.className = held.length < 2 ? '' : 'warn';
    note.textContent = (held.length < 2
      ? (held.length ? `This viewer holds one SM (${held[0]}), so there is no other SM to compare it with.`
                     : 'This viewer holds no SM schema, so there is nothing to compare.')
      : sel.length < 2
      ? 'select 2+ SM versions to compare'
      : pending.length ? `fetching ${pending.join(', ')}…`
      : `only ${ready.length} selected SM loaded — need 2+`) +
      (kept ? ' — showing the previous comparison until then' : '');
    // The COMPARISON needs 2+ SMs; the attestation table does not — its columns
    // follow the selection, so it re-renders even at one SM.
    if (state.attestLoaded) renderAttest();
    return;
  }
  note.className = pending.length ? 'warn' : '';
  // A default boot compares only the modern SMs, so say the fleet is bigger.
  const hidden = state.archSelSource === 'default'
    ? state.archList.filter(hasSchema).length - sel.length : 0;
  note.textContent =
    (pending.length ? `${pending.join(', ')} still fetching… ` : '') +
    `comparing ${ready.length} arches` +
    (hidden > 0 ? ` — ${hidden} older SMs load on demand (check one, or Show All)` : '') +
    (sel.length === 2 && ready.length === 2
      ? ' — baseline = the older SM ("added" = new in the newer)' : '');

  // Columns ALWAYS oldest → newest by SM number (mirror serve.py). With exactly 2
  // SMs the baseline is the numerically smaller one, so "added" = new in the newer.
  state.order = sortArchsOldestFirst(ready);
  const deriveds = state.order.map(a => state.derived.get(a));
  // Pair (added/removed) semantics ONLY when the user SELECTED exactly two SMs and
  // both are loaded — three checked with one pending is not a pair.
  const pairIdx = sel.length === 2 && state.order.length === 2 ? [0, 1] : null;
  state.pairRoute = pairIdx ? [state.order[0], state.order[1]] : null;
  const pairFilter = pairFilterForComparison(
    state.pairFilter, state.pairFilterKey, state.pairRoute);
  state.pairFilter = pairFilter.mode;
  state.pairFilterKey = pairFilter.key;
  state.matrix = computeMatrix(deriveds, pairIdx, state.xarchAdj);
  // adj only ever reaches the combination bucket (computeVocabDiff consults it
  // for 'vocabChains' alone), so every bucket can be built the same way.
  for (const b of VOCAB.values()) {
    b.diff = computeVocabDiff(deriveds, b.field, false, state.xarchAdj);
    b.all = null;               // the full-union cache follows the selection
    b.limit = 400;
    b.open = { all: false, set: new Set() };
  }
  state.matrixLimit = 500;
  $('tok-expand-all').textContent = 'expand all';
  buildPresenceSelects();
  renderPairSummary();
  renderSummary(deriveds);
  $('tabs').style.display = 'flex';
  showTab(document.querySelector('.tab.active').dataset.tab);
  renderMatrix();
  renderVocab();
  // Attest links resolve against loaded schemas — refresh when the loaded set
  // changes while the tab has already rendered.
  if (state.attestLoaded) renderAttest();
}

function renderPairSummary() {
  const filters = $('delta-filters');
  if (!state.matrix?.pair || !state.pairRoute || state.order.length !== 2) {
    filters.style.display = 'none';
    resetPairFilter();
    return;
  }
  const p = state.matrix.pair;
  filters.style.display = 'flex';
  filters.title = `${displayArch(state.pairRoute[0])} → ${displayArch(state.pairRoute[1])}: added / removed are relative to the older SM; modified includes changed variant shapes and modifier vocabulary.`;
  filters.querySelectorAll('[data-delta]').forEach(button => {
    const kind = button.dataset.delta;
    const count = !kind ? state.matrix.total : kind === 'modified' ? p.added + p.removed + p.changed : p[kind];
    button.textContent = `${kind || 'all'} ${count}`;
  });
  syncPairFilterButtons();
}

function setPairFilter(kind) {
  state.pairFilter = kind || '';
  syncPairFilterButtons();
  renderMatrix();
}
function buildPresenceSelects() {
  for (const [id, src] of [['op-presence', state.matrix],
                           ['tok-presence', VOCAB.get('vocab').diff]]) {
    const sel = $(id);
    const prev = sel.value;
    const rows = src ? src.rows : [];
    const nMatch = mode => { const p = presencePred(mode); let n = 0; for (const r of rows) if (p(r)) n++; return n; };
    const opt = (value, label, enabled = true) =>
      `<option value="${esc(value)}"${enabled ? '' : ' disabled'}>${esc(label)}</option>`;
    let html = opt('', 'all');
    if (id === 'op-presence') html += opt('differ', 'any difference');
    state.order.forEach(a => {           // 'new on X' vs the last major generation
      const gen = newGenBase(a);
      if (gen === null) return;          // ≤75: no prior generation in scope
      const base = newBaseArch(a);
      html += opt(`new:${a}`, `new on ${shortArch(a)} (vs ${base ? shortArch(base) : gen})`,
                  !!base && nMatch(`new:${a}`) > 0);
    });
    state.order.forEach(a => { html += opt(`miss:${a}`, `missing from ${shortArch(a)}`, nMatch(`miss:${a}`) > 0); });
    state.order.forEach(a => { html += opt(`uniq:${a}`, `unique to ${shortArch(a)}`, nMatch(`uniq:${a}`) > 0); });
    sel.innerHTML = html;
    // A previously-selected option that became zero-entry resets to '' — never
    // leave the select on a disabled option.
    const prevOpt = [...sel.options].find(o => o.value === prev);
    sel.value = prevOpt && !prevOpt.disabled ? prev : '';
  }
}

// Counts reuse deriveArch maps; opcode ids and schema records are distinct populations.
function renderSummary(deriveds) {
  const el = $('summary'), row = $('summary-row');
  el.innerHTML = '';
  const rowBits = [];
  deriveds.forEach((d, di) => {
    // Card identity = the SERVED arch name (state.order), never the _meta stamp:
    // deriveArch prefers _meta.arch for d.arch, so comparing the two could never
    // catch a mismatched stamp — and a bad stamp must not break the lookup.
    const served = state.order[di] || d.arch;
    const entry = state.archList.find(e => e.arch === served) || {};
    let nIds = 0;
    for (const op of d.opcodes.values()) nIds += op.count;
    rowBits.push(`<span>${esc(shortArch(served))} <b>${d.nOpcodes}</b></span>`);
    const card = mk('div', 'sum-card');
    // Meta line: schema size, plus the _meta.arch stamp only when it exists and
    // disagrees with the served name (a real provenance signal).
    const metaBits = [];
    if (entry.bytes) metaBits.push(fmtMB(entry.bytes) + ' schema');
    if (d.meta.arch && d.meta.arch !== served) metaBits.push('stamped ' + d.meta.arch);
    card.innerHTML =
      `<div class="arch">${esc(served)}${entry.primary ? '<span class="primary-tag">primary</span>' : ''}` +
      `<a class="open-arch" target="_top" href="${esc(viewerOpcodeHref(served, ''))}">open viewer ↗</a></div>` +
      `<div class="kpis">` +
      `<span class="kpi" title="mnemonics this schema models — the matrix rows"><span class="kv">${d.nOpcodes}</span><span class="kl">opcodes</span></span>` +
      `<span class="kpi" title="distinct opcode ids (mnemonic + 12-bit opcode, bit 91 included) — what a matrix cell counts"><span class="kv">${nIds}</span><span class="kl">opcode ids</span></span>` +
      `<span class="kpi" title="raw variant records in the schema — the main viewer's count; several records can share one opcode id (a split), which is representation, not a difference"><span class="kv kv-dim">${d.nVariants}</span><span class="kl">schema records</span></span>` +
      `<span class="kpi" title="distinct real modifier atoms (values split on '.')"><span class="kv">${d.vocab.size}</span><span class="kl">modifier tokens</span></span>` +
      `<span class="kpi" title="dotted modifier values kept whole (CONSTANT.VC.PRIVATE) — the combinations those tokens appear in"><span class="kv">${d.vocabChains ? d.vocabChains.size : 0}</span><span class="kl">combinations</span></span>` +
      `<span class="kpi" title="reserved/underived placeholder entries (INVALID/UNKNOWN/???) — not real ISA tokens"><span class="kv kv-dim">${d.vocabRsv.size}</span><span class="kl">reserved</span></span>` +
      `</div>` +
      (metaBits.length ? `<div class="meta">${esc(metaBits.join(' · '))}</div>` : '');
    el.appendChild(card);
  });
  row.innerHTML = `<span class="lab">opcodes per SM</span> ${rowBits.join(' · ')} <span class="lab">· totals</span>`;
}

$('tabs').addEventListener('click', e => {
  const t = e.target.closest('.tab'); if (!t) return;
  document.querySelectorAll('.tab').forEach(x => x.classList.toggle('active', x === t));
  showTab(t.dataset.tab);
  persistDiffState();
});
function showTab(name) {
  document.querySelectorAll('.tab').forEach(t=>t.setAttribute('aria-current',t.dataset.tab===name?'page':'false'));
  $('matrix-card').style.display = name === 'matrix' ? '' : 'none';
  $('vocab-card').style.display = name === 'vocab' ? '' : 'none';
  $('attest-card').style.display = name === 'attest' ? '' : 'none';
  if (name === 'attest') ensureAttest();
  // A recompare under an inactive tab measures a display:none matrix (all widths
  // 0) — re-judge the h-scroll fallback once actually visible.
  if (name === 'matrix') syncMatrixScroll();
}

/* attestation tab — /api/attest_matrix is a server-side artifact spanning ALL
   archs, independent of the arch checkboxes, so it is fetched once, lazily, on
   first tab open and cached. {available:false} shows a note, not an error. */
async function ensureAttest() {
  if (state.attestLoaded) { renderAttest(); return; }
  state.attestLoaded = true;
  try {
    const r = await fetch('api/attest_matrix');
    const d = await r.json();
    state.attestMatrix = (d && d.ok && d.available) ? d
                       : (d && d.ok) ? { unavailable: true } : null;
  } catch (e) {
    state.attestMatrix = null;
  }
  renderAttest();
}

/* real archs (rows > 0) / present (has an artifact) / zero counts of one row. */
function archAttestLookup(arch) {
  if (state.attestLookup.has(arch)) return state.attestLookup.get(arch);
  const schema = state.schemas.get(arch), d = state.derived.get(arch);
  if (!schema || !d) return undefined;
  const keyMap = new Map();
  const variants = schema.variants || {};
  for (const key in variants) {
    const v = variants[key];
    const src = v.source_key || key;
    keyMap.set(key, { base: v.base_name || stripKey(src).split(/[_:]/)[0], src });
  }
  for (const key in variants) {
    const src = variants[key].source_key || key;
    if (!keyMap.has(src)) keyMap.set(src, keyMap.get(key));
  }
  const lk = { keyMap, hasBase: n => d.opcodes.has(n) };
  state.attestLookup.set(arch, lk);
  return lk;
}

function renderAttest() {
  const tbl = $('attest-tbl'), note = $('att-note'), m = state.attestMatrix;
  if (!m || m.unavailable) {
    tbl.querySelector('thead').innerHTML = '';
    tbl.querySelector('tbody').innerHTML = '';
    $('att-counters').textContent = '';
    $('attest-more').innerHTML = '';
    note.textContent = m && m.unavailable
      ? 'This installation has no historical compiler counts. The other comparisons are available.'
      : 'Could not load /api/attest_matrix (the viewer server may be older than this page).';
    return;
  }
  note.textContent = '';
  const archs = m.archs, avail = new Set(m.available_archs || []);
  const insKeyMatched = m.ins_key_matched || {};
  // Columns follow the page's SM selection unless the toggle says all. The matrix
  // spans every arch; an empty intersection falls back to all columns.
  const selSet = new Set(selectedArchs());
  const follow = $('att-follow').checked && selSet.size > 0;
  let showIdx = archs.map((_, i) => i)
    .filter(i => !follow || selSet.has(archs[i]));
  if (!showIdx.length) showIdx = archs.map((_, i) => i);
  // The sort must never key on a column the filter just hid — the rows would order
  // by invisible data. Fall back to the default sort in that case.
  const visibleArchs = new Set(showIdx.map(i => archs[i]));
  if (state.attestSort.col !== 'vk' && state.attestSort.col !== 'real'
      && !visibleArchs.has(state.attestSort.col)) {
    state.attestSort = { col: 'real', dir: -1 };
  }
  const arrow = c => state.attestSort.col === c
    ? `<span class="dir">${state.attestSort.dir > 0 ? '▲' : '▼'}</span>` : '';
  tbl.querySelector('thead').innerHTML =
    `<tr><th class="sortable" data-sort="vk">variant key${arrow('vk')}</th>` +
    `<th class="r sortable" data-sort="real" title="Archs with real-compiler evidence / archs with an attestation artifact">real${arrow('real')}</th>` +
    showIdx.map(i => { const a = archs[i];
      return `<th class="r sortable" data-sort="${esc(a)}">${esc(displayArch(a))}${arrow(a)}${avail.has(a) ? '' :
      ' <span class="uniq-tag miss" title="no attestation artifact for this arch">n/a</span>'}</th>`; }).join('') + '</tr>';

  const filt = $('att-filter').value.trim().toLowerCase();
  const pres = $('att-presence').value;
  let rows = Object.entries(m.variants).filter(([vk, counts]) => {
    if (filt && !vk.toLowerCase().includes(filt)) return false;
    const c = attClassify(counts);
    if (pres === 'split') return c.real > 0 && c.zero > 0;
    if (pres === 'oracle') return c.real === 0 && c.present > 0;
    return true;
  });
  const { col: sortCol, dir: sortDir } = state.attestSort;
  rows.sort((a, b) => attestRowCompare(a, b, sortCol, sortDir, archs));

  const total = Object.keys(m.variants).length;
  $('att-counters').textContent = `${rows.length}${(filt || pres) ? ' of ' + total : ''} variant${rows.length === 1 ? '' : 's'}`;

  const tbody = tbl.querySelector('tbody');
  tbody.innerHTML = '';
  const frag = document.createDocumentFragment();
  for (const [vk, counts] of rows.slice(0, state.attestLimit)) {
    const tr = document.createElement('tr');
    const cls = attClassify(counts);
    const ikArchs = insKeyMatched[vk] || [];
    // vk deep-links to the NEWEST arch whose OWN schema confirms this key, with
    // the base opcode taken from that schema — never string-split from the key.
    // Prefer archs with exact (non-≈) real evidence; degrade to unlinked.
    let linkIdx = -1, linkBase = null, linkSrc = null;
    for (const wantReal of [true, false]) {
      for (let i = counts.length - 1; i >= 0; i--) {
        if (counts[i] == null) continue;
        if (wantReal && !(counts[i] > 0 && !ikArchs.includes(archs[i]))) continue;
        const lk = archAttestLookup(archs[i]);
        const hit = lk && lk.keyMap.get(vk);
        if (hit) { linkIdx = i; linkBase = hit.base; linkSrc = hit.src; break; }
      }
      if (linkIdx >= 0) break;
    }
    const vkCell = linkIdx >= 0
      ? `<td class="tok-cell" title="${esc(vk)} — open ${esc(linkBase)} on ${esc(archs[linkIdx])}">` +
        `<a target="_top" href="${esc(viewerOpcodeHref(archs[linkIdx], linkBase, linkSrc))}">${esc(vk)}</a></td>`
      : `<td class="tok-cell" title="${esc(vk)}">${esc(vk)}</td>`;
    tr.innerHTML = vkCell +
      `<td class="r n-dim">${cls.real}/${cls.present}</td>` +
      showIdx.map(i => {
        const c = counts[i];
        const a = archs[i];
        if (c == null) return `<td class="r"><span class="arch-badge off">n/a</span></td>`;
        if (c > 0) {
          const ik = ikArchs.includes(a);
          const lk = archAttestLookup(a);
          const href = attestCellHref(a, vk, ik,
            lk ? lk.keyMap : null, lk ? lk.hasBase : null);
          const title = `${a}: ${c.toLocaleString()} historical compiler observations` +
            (ik ? ' — matched via an ins_key sibling (this exact key may not exist on this arch); click: ISA search for the family' : '');
          const badge = `<span class="arch-badge on" title="${esc(title)}">${esc(fmtCount(c))}${ik ? '≈' : ''}</span>`;
          return `<td class="r">${href
            ? `<a class="att-link" target="_top" href="${esc(href)}">${badge}</a>` : badge}</td>`;
        }
        return `<td class="r"><span class="arch-badge" title="${esc(a)}: in the schema, absent from the historical sample">0</span></td>`;
      }).join('');
    frag.appendChild(tr);
  }
  tbody.appendChild(frag);

  showMore('attest-more', rows.length > state.attestLimit &&
    `show all ${rows.length} rows (${rows.length - state.attestLimit} more)`,
    () => { state.attestLimit = Infinity; renderAttest(); });
}
$('att-filter').addEventListener('input', () => { state.attestLimit = 300; renderAttest(); });
$('att-presence').addEventListener('change', () => { state.attestLimit = 300; renderAttest(); });
$('att-follow').addEventListener('change', () => renderAttest());
// Delegated sortable-header clicks (the thead element persists across renders).
// Re-click toggles direction; a new column starts desc for counts, asc for the vk.
$('attest-tbl').querySelector('thead').addEventListener('click', e => {
  const th = e.target.closest('th[data-sort]');
  if (!th) return;
  const col = th.dataset.sort;
  if (state.attestSort.col === col) state.attestSort.dir = -state.attestSort.dir;
  else state.attestSort = { col, dir: col === 'vk' ? 1 : -1 };
  state.attestLimit = 300;
  renderAttest();
});

function absentVerdict(op, arch) {
  const cell = state.xarchVerdicts?.mnemonics?.[op]?.[arch];
  const status = cell?.status || 'unprobed';
  const counts = cell?.counts || {};
  if (status.startsWith('decodes_as:')) {
    const other = status.slice('decodes_as:'.length);
    return {
      cls: 'rename', label: '→ ' + other, op2: other,
      title: `${arch}: oracle-confirmed decode as ${other}, not ${op}`,
    };
  }
  const [cls, label, title] = new Map([
    ['oracle_decodes_unmodeled', ['hole', 'oracle only', `${arch}: oracle decodes ${op} (${counts.same_mnemonic || 0} witnesses), but the schema does not model it`]],
    ['oracle_refuses', ['confirmed', 'refused', `${arch}: oracle rejected all ${counts.probed || 0} validated cross-arch witnesses`]],
    ['oracle_confirmed_not_present', ['confirmed', 'not present', `${arch}: validated witnesses were refused or decoded as another mnemonic`]],
  ]).get(status) || ['unprobed', 'unprobed', `${arch}: no oracle verdict artifact for this schema absence`];
  return { cls, label, title };
}

function renderMatrix() {
  if (!state.matrix) return;
  const tbl = $('matrix-tbl');
  tbl.querySelector('thead').innerHTML =
    '<tr><th>opcode</th>' +
    state.order.map(a => `<th class="r">${esc(shortArch(a))}</th>`).join('') + '</tr>';

  const filt = $('op-filter').value.trim().toUpperCase();
  const mode = $('op-sort').value;
  let rows = sortMatrixRows(state.matrix.rows, mode);
  if (filt) rows = rows.filter(r => r.op.toUpperCase().includes(filt));
  if (state.pairFilter && state.order.length === 2)
    rows = rows.filter(r => pairFilterPass(r, state.pairFilter));
  const pres = $('op-presence').value;
  if (pres) rows = rows.filter(presencePred(pres));

  const uniq = state.matrix.uniquePerArch;
  const uniqTxt = uniq.some(n => n)
    ? ' · unique ' + state.order.flatMap((a, i) =>
        uniq[i] ? [`${esc(shortArch(a))}: <b>${uniq[i]}</b>`] : []).join(' · ')
    : '';
  const pairDiff = state.matrix.pair
    ? state.matrix.pair.added + state.matrix.pair.removed + state.matrix.pair.changed
    : state.matrix.differ;
  $('op-counters').innerHTML =
    `<b>${state.matrix.total}</b> opcodes total · ` +
    `<b>${state.matrix.common}</b> common to all · ` +
    `<span class="diff">${pairDiff} differ</span>` +
    uniqTxt +
    (filt || pres || state.pairFilter ? ` · ${rows.length} shown` : '');

  const tbody = tbl.querySelector('tbody');
  tbody.innerHTML = '';
  const frag = document.createDocumentFragment();
  const shown = rows.slice(0, state.matrixLimit);
  for (const r of shown) {
    const tr = mk('tr', 'oprow' + (r.anyAbsent ? ' absent' : ''));
    tr.dataset.op = r.op;
    // Explicit per-arch uniqueness, named right on the row.
    const tag = r.uniqueTo >= 0
      ? `<span class="uniq-tag">only ${esc(state.order[r.uniqueTo])}</span>`
      : r.missingFrom >= 0
        ? `<span class="uniq-tag miss">not in ${esc(state.order[r.missingFrom])}</span>`
        : '';
    const delta = r.pairKind && r.pairKind !== 'unchanged'
      ? `<span class="pair-kind ${r.pairKind}">${r.pairKind}</span>` : '';
    tr.innerHTML = `<td class="op-cell"><button class="row-toggle" aria-expanded="false" aria-label="Details for ${esc(r.op)}"><span class="caret" aria-hidden="true">▸</span>${esc(r.op)}</button>${tag}${delta}</td>` +
      r.counts.map((c, i) => {
        if (c !== null) {
          const href = viewerOpcodeHref(state.order[i], r.op);
          return `<td class="r${r.allEqual ? ' n-dim' : ''}">${c}` +
            `<a class="deep-link" target="_top" href="${esc(href)}" aria-label="Open ${esc(r.op)} on ${esc(state.order[i])} in the main viewer">↗</a></td>`;
        }
        const v = absentVerdict(r.op, state.order[i]);
        const body = `<span class="xv ${v.cls}" title="${esc(v.title)}">${esc(v.label)}</span>`;
        return `<td class="r absent-cell">${v.op2
          ? `<a class="xv-link" target="_top" href="${esc(viewerOpcodeHref(state.order[i], v.op2))}">${body}</a>`
          : body}</td>`;
      }).join('');
    tr.addEventListener('click', e => {
      if (!e.target.closest('a')) toggleDetail(tr, r.op);
    });
    frag.appendChild(tr);
  }
  tbody.appendChild(frag);

  showMore('matrix-more', rows.length > state.matrixLimit &&
    `show all ${rows.length} rows (${rows.length - state.matrixLimit} more)`,
    () => { state.matrixLimit = Infinity; renderMatrix(); });
  syncMatrixScroll();
}
$('op-filter').addEventListener('input', () => { state.matrixLimit = 500; renderMatrix(); });
$('op-sort').addEventListener('change', () => renderMatrix());
$('op-presence').addEventListener('change', () => { state.matrixLimit = 500; renderMatrix(); });
document.querySelectorAll('#delta-filters [data-delta]').forEach(button =>
  button.addEventListener('click', () => setPairFilter(button.dataset.delta)));

/* What each oracle verdict means for ONE absent opcode id, as [cell, tooltip].
   A Map: a verdict string must never reach Object.prototype. */
const OPCODE_ID_VERDICT = new Map([
  ['ROUTES-ELSEWHERE', (v, op, a) => [`<span class="xv rename">→ ${esc(v.routes_to || '?')}</span>`,
    `${a}: nvdisasm decodes a witness word of this id as ${v.routes_to} (${v.nvdisasm_on_missing || ''})`]],
  ['ORACLE-REJECTS', (v, op, a) => ['<span class="xv confirmed">refused</span>',
    `${a}: nvdisasm rejects the witness word of this id (${v.nvdisasm_on_missing || ''})`]],
  ['SCHEMA-GAP', (v, op, a) => ['<span class="xv hole">oracle only</span>',
    `${a}: nvdisasm prints ${op} for a witness word of this id but this schema does not model it (${v.nvdisasm_on_missing || ''})`]],
]);

function toggleDetail(tr, op) {
  const open = tr.nextElementSibling && tr.nextElementSibling.classList.contains('det');
  document.querySelectorAll('tr.det').forEach(x => x.remove());
  document.querySelectorAll('tr.oprow.open').forEach(x => {
    x.classList.remove('open');
    x.querySelector('.caret').textContent = '▸';
    x.querySelector('.row-toggle').setAttribute('aria-expanded','false');
  });
  if (open) return;
  tr.classList.add('open');
  tr.querySelector('.caret').textContent = '▾';
  tr.querySelector('.row-toggle').setAttribute('aria-expanded','true');

  const deriveds = state.order.map(a => state.derived.get(a));
  const det = computeOpcodeDetail(deriveds, op, state.xarchAdj);
  const dtr = mk('tr', 'det'), td = document.createElement('td');
  td.colSpan = 1 + state.order.length;
  const inner = mk('div', 'det-inner'), content = document.createElement('div');
  content.className = 'det-content';
  inner.appendChild(content);

  // one-click "open this opcode in the main viewer", one per column; the browsed
  // SM (?b= emphasis) gets the highlight
  const ents = deriveds.map(d => d.opcodes.get(op) || null);
  const curArch = emphasisArch();
  const openRow = mk('div', 'det-openrow');
  openRow.appendChild(mk('span', 'lab', 'open in viewer:'));
  state.order.forEach((a, i) => {
    if (ents[i]) {
      const link = mk('a', 'det-open' + (a === curArch ? ' cur' : ''), `open ${shortArch(a)} ↗`);
      link.target = '_top';
      link.href = viewerOpcodeHref(a, op);
      if (a === curArch) link.title = 'The browsed SM';
      openRow.appendChild(link);
    } else {
      const span = mk('span', 'det-open-absent', `${shortArch(a)} —`);
      span.title = `${op} is not modeled on ${a}`;
      openRow.appendChild(span);
    }
  });
  content.appendChild(openRow);

  // --- variant shapes table ---
  const nSplit = det.shapes.filter(s => s.splitOnly).length;
  const t1 = mk('div', 'det-title', `opcode ids (${det.shapes.length}) — mnemonic + 12-bit opcode` +
    (nSplit ? ` · ${nSplit} split into a different number of schema variants somewhere (×N, not a difference)` : ''));
  t1.title = '×N counts the schema variants sharing one id on an SM: a MUX/dtype split ' +
    'or an alias key. That is representation, never a difference.';
  content.appendChild(t1);
  const st = mk('table', 'shapes');
  st.innerHTML = '<thead><tr><th>shape</th>' +
    state.order.map(a => `<th>${esc(shortArch(a))}</th>`).join('') + '</tr></thead>';
  const sb = document.createElement('tbody');
  for (const s of det.shapes) {
    const row = mk('tr', (!s.everywhere || s.formDiffer) ? 'partial' : '');
    let html = `<td>${esc(s.shape)}</td>`;
    s.per.forEach((srcs, i) => {
      if (!srcs) {
        // an absent opcode id: name what nvdisasm said for a witness word of this
        // id on that SM (oracle artifact, --kind opcodes), else '—'
        const v = state.xarchAdj ? state.xarchAdj.get(adjKey('opcodes', op, s.shape, state.order[i])) : null;
        const say = v && OPCODE_ID_VERDICT.get(v.verdict);
        const lab = !v ? ['—', `${state.order[i]}: not modeled; no oracle verdict for this opcode id yet`]
          : say ? say(v, op, state.order[i])
          : ['<span class="xv unprobed">unverified</span>', `${state.order[i]}: no witness word could be handed to nvdisasm for this id`];
        html += `<td class="no" title="${esc(lab[1])}">${lab[0]}</td>`;
        return;
      }
      const mult = srcs.length > 1
        ? ` <span class="mult-dim" title="${srcs.length} schema variants share this opcode id here: a split of one encoding space, not a difference">×${srcs.length}</span>` : '';
      const fs = s.formStatus ? s.formStatus[i] : null;
      const form = fs === 'no'
        ? ` <span class="xv hole" title="${esc(state.order[i])}: a form of this id another SM models (a fixed-bit partition member) is NOT printed here per nvdisasm — a real difference inside the id">form ≠</span>`
        : fs === 'gap'
          ? ` <span class="xv hole" title="${esc(state.order[i])}: nvdisasm prints a form of this id that another SM models, but this schema lacks it (SCHEMA-GAP)">form gap</span>`
        : fs === 'unverified'
          ? ` <span class="xv unprobed" title="${esc(state.order[i])}: another SM models a form of this id (a fixed-bit split) this schema does not; no oracle verdict yet on whether these bits print here">form ?</span>`
          : '';
      const href = viewerOpcodeHref(state.order[i], op, srcs[0]);
      html += `<td class="yes" title="${esc(srcs.join(', '))}${fs === 'covered' ? ' · every form another SM models prints here too (oracle-covered)' : ''}">✓${mult}${form}` +
        `<a class="deep-link" target="_top" href="${esc(href)}" aria-label="Open this variant on ${esc(state.order[i])}">↗</a></td>`;
    });
    row.innerHTML = html;
    sb.appendChild(row);
  }
  st.appendChild(sb);
  content.appendChild(st);

  // modifier tokens, grouped by per-arch presence signature
  const nPartial = det.tokens.filter(t => !t.everywhere).length;
  const t2 = mk('div', 'det-title', `modifier tokens (${det.tokens.length} real, ${nPartial} not in every arch)`);
  content.appendChild(t2);
  if (!det.tokens.length) {
    content.appendChild(mk('div', 'none-note', 'no real modifier tokens for this opcode'));
  } else {
    content.appendChild(renderTokenGroups(det.tokens, false, op));
  }
  // Modifier COMBINATIONS: the dotted values whole. Inert chips — the witness
  // oracle certifies single tokens, not whole chains.
  if (det.chains && det.chains.length) {
    const realRows = det.chains.filter(t => t.real);
    const reprRows = det.chains.filter(t => !t.everywhere && !t.real);
    const t3 = mk('div', 'det-title', `modifier combinations (${det.chains.length} dotted values, ` +
      `${realRows.length} differ or unverified` +
      (reprRows.length ? `, ${reprRows.length} explained (oracle-covered spelling / a missing atom / a missing instruction)` : '') + ')');
    t3.title = 'A row is a difference when nvdisasm does not print the combination on ' +
      'some SM that has every atom for this instruction (oracle artifact), or when no ' +
      'verdict exists yet (?). Not a difference: nvdisasm prints it but the schema spells ' +
      'it via separate fields (≈), an atom is missing (a token difference, listed above), ' +
      'or the instruction is not modeled (·).';
    content.appendChild(t3);
    if (realRows.length) content.appendChild(renderTokenGroups(realRows, false, op, true));
    else {
      content.appendChild(mk('div', 'none-note', 'every combination difference here is explained (oracle-covered spelling, a missing atom, or a missing instruction)'));
    }
    if (reprRows.length) {
      const dets = mk('details', 'rsv-details');
      dets.appendChild(mk('summary', '', `not combination differences (${reprRows.length}) — nvdisasm prints it there, spelled via separate fields (≈); an atom missing there (a token difference); or the instruction absent there (·)`));
      dets.appendChild(renderTokenGroups(reprRows, false, op, true));
      content.appendChild(dets);
    }
  }
  // Reserved/underived placeholders — collapsed and de-emphasized: their
  // cross-arch churn is derivation noise, not ISA.
  if (det.tokensRsv.length) {
    const dets = mk('details', 'rsv-details');
    const sum = document.createElement('summary');
    sum.textContent = `reserved / underived tokens (${det.tokensRsv.length})`;
    sum.title = 'Placeholders such as INVALID*, UNKNOWN* and ???* come from underived learned modifier-table values. Their cross-architecture churn is derivation noise, not an ISA difference.';
    dets.appendChild(sum);
    dets.appendChild(renderTokenGroups(det.tokensRsv, true, op));
    content.appendChild(dets);
  }

  td.appendChild(inner);
  dtr.appendChild(td);
  tr.after(dtr);
}

/* Token chips grouped by presence signature: "in all N" first, then each distinct
   arch combination, labelled with which arches have the tokens. */
function renderTokenGroups(tokens, rsv, op, inert = false) {
  const bySig = new Map();
  for (const t of tokens) {
    const st = t.status || t.inArch.map(b => (b ? 'has' : 'lacks'));   // tokens: plain 'not in'
    const sig = st.join('|');
    let g = bySig.get(sig);
    if (!g) bySig.set(sig, g = { inArch: t.inArch, status: st, toks: [] });
    g.toks.push(t.token);
  }
  const nIn = g => g.inArch.filter(Boolean).length;
  const groups = [...bySig.values()].sort((a, b) =>
    nIn(b) - nIn(a) || a.inArch.join().localeCompare(b.inArch.join()));
  const wrap = document.createElement('div');
  const CAP = 400;
  for (const g of groups) {
    const div = mk('div', 'tok-grp');
    const present = state.order.filter((_, i) => g.inArch[i]);
    const absent = state.order.filter((_, i) => !g.inArch[i]);
    const lab = mk('div', 'tok-grp-label');
    // Name WHY each absent SM is absent, in the words CHAIN_STATUS gives.
    const byWhy = new Map();
    state.order.forEach((a, i) => {
      if (g.inArch[i]) return;
      const st = CHAIN_STATUS.get(g.status[i]);
      const k = st ? st.word : 'not in';
      if (!byWhy.has(k)) byWhy.set(k, { tone: st ? st.tone : 'neg', archs: [] });
      byWhy.get(k).archs.push(a);
    });
    const why = [...byWhy].map(([k, v]) =>
      `<span class="${v.tone}">· ${esc(k)} ${esc(v.archs.join(', '))}</span>`).join(' ');
    lab.innerHTML = (absent.length
      ? `only ${esc(present.join(' + '))} ${why}`
      : `in all ${state.order.length} selected arches`) +
      ` <span class="cnt">(${g.toks.length})</span>`;
    div.appendChild(lab);
    const chips = mk('div', 'chips');
    // Real chips deep-link to the ISA search on an arch that HAS the token (prefer
    // the emphasis SM); reserved stay inert.
    const curArch = emphasisArch();
    const linkArch = present.includes(curArch) ? curArch : present[0];
    const renderChips = limit => {
      chips.innerHTML = '';
      for (const tok of g.toks.slice(0, limit)) {
        const linked = !rsv && !inert && linkArch;
        const c = mk(linked ? 'a' : 'span', 'chip' + (rsv ? ' rsv' : (absent.length ? ' partial' : '')), tok);
        if (linked) armModifierWitness(c, linkArch, op, tok, absent);
        chips.appendChild(c);
      }
      if (g.toks.length > limit)
        moreBtn(chips, `show all ${g.toks.length} tokens`, () => renderChips(Infinity));
    };
    renderChips(CAP);
    div.appendChild(chips);
    wrap.appendChild(div);
  }
  return wrap;
}

/* Grouped per instruction: the default render is ONE row per union instruction —
   "N differing tokens" plus a per-arch summary — expandable to the per-token
   rows. Both the real and the reserved buckets share this renderer. Efficiency
   contract for 30k+ rows: rows are HTML strings appended in chunks of real DOM
   (so find-in-page works when fully expanded), group toggles are delegated per
   tbody, and a generation counter cancels superseded chunked appends. */
function armPendingModifierWitnesses(root) {
  for (const el of root.querySelectorAll(
      'a[data-modifier-witness]:not([data-witness-armed])')) {
    el.dataset.witnessArmed = '1';
    let absent = [];
    try { absent = JSON.parse(el.dataset.witnessAbsent || '[]'); }
    catch (_e) { /* fail-closed certification will reject malformed data */ }
    armModifierWitness(el, el.dataset.witnessArch, el.dataset.witnessOp,
                       el.dataset.witnessToken, absent);
  }
}

/* Exactly-3-char bubble text: 1000+ → floor-K ('1K'); an arch carrying ALL of the
   group's tokens → 'ALL'. */
function vocabGroupRowHtml(op, rows, isOpen, field, noun = 'token') {
  // Per-arch counts are per-INSTRUCTION: does this arch carry the token ON this
  // opcode, not merely anywhere in its vocabulary. The '—' group falls back to
  // global presence.
  const word = state.showAllMods ? noun : 'differing ' + noun;
  const pres = state.order.map((a, i) => {
    const av = op === '—' ? null : state.derived.get(a)?.[field];
    const cnt = rows.reduce((n, r) => {
      if (op === '—') return n + (r.has[i] ? 1 : 0);
      const s = av && av.get(r.token);
      return n + (s && s.has(op) ? 1 : 0);
    }, 0);
    const all = cnt > 0 && cnt >= rows.length;
    return `<span class="vb ${cnt ? (all ? 'on all' : 'on') : 'off'}" title="${esc(
      `${a} carries ${cnt} of the ${rows.length} ${word}${rows.length === 1 ? '' : 's'} on this instruction`)}">` +
      `${esc(fmtBubble(cnt, rows.length))}</span>`;
  }).join('');
  return `<tr class="vgrp${isOpen ? ' open' : ''}" data-op="${esc(op)}"><td>${pres}</td>` +
    `<td class="ins-cell"><button class="row-toggle" aria-expanded="${isOpen}" aria-label="Modifiers for ${esc(op)}"><span class="caret" aria-hidden="true">${isOpen ? '▾' : '▸'}</span><span class="op-name">${esc(op)}</span></button></td>` +
    `<td class="tok-cnt"><b>${rows.length}</b> ${word}${rows.length === 1 ? '' : 's'}</td></tr>`;
}

/* One vocab-diff table, shared by the real and reserved buckets. Returns
   { nRows, nGroups }. */
/* Fixed vocab column widths, canvas-measured with the cells' real fonts over the
   FULL diff — never the filtered view — so expanding a group, filtering or
   show-more can never move the columns and no truncation is needed. Cached on the
   diff object, recomputed only when the arch selection changes. */
function vocabColWidths(diff) {
  if (diff._colw && diff._colw.n === state.order.length) return diff._colw;
  const ctx = vocabColWidths._ctx ||
    (vocabColWidths._ctx = document.createElement('canvas').getContext('2d'));
  const mono = getComputedStyle(document.documentElement).getPropertyValue('--mono');
  let ins = 0, tok = 0;
  ctx.font = '600 12px ' + mono;              // group .op-name / linked instruction
  const ops = new Set();
  for (const r of diff.rows) for (const op of (r.opcodes?.length ? r.opcodes : ['—'])) {
    if (!ops.has(op)) { ops.add(op); ins = Math.max(ins, ctx.measureText(op).width); }
  }
  ctx.font = '12px ' + mono;                  // token cell
  for (const r of diff.rows) tok = Math.max(tok, ctx.measureText(r.token).width);
  return diff._colw = {
    n: state.order.length,
    pres: state.order.length * 31 + 21,       // 28px bubble + 3px gap each + padding
    ins: Math.ceil(ins) + 71,                 // caret 14 + '+N' badge ~36 + padding
    tok: Math.min(560, Math.max(175, Math.ceil(tok) + 21)),  // floor: 'NNNN differing tokens'
  };
}

function renderVocabTable(bk, diff, filt, insFilt, pres) {
  const tbl = $(bk.tbl), noun = bk.noun;
  const w = vocabColWidths(diff);
  let cg = tbl.querySelector('colgroup');
  if (!cg) cg = tbl.insertBefore(document.createElement('colgroup'), tbl.firstChild);
  cg.innerHTML = `<col style="width:${w.pres}px"><col style="width:${w.ins}px"><col style="width:${w.tok}px">`;
  tbl.style.tableLayout = 'fixed';
  tbl.style.width = (w.pres + w.ins + w.tok) + 'px';
  // Column legend: fixed-width arch slots (.vb-h) aligned over the fixed-width
  // bubbles below.
  tbl.querySelector('thead').innerHTML =
    '<tr><th>' +
    state.order.map(a => `<span class="vb-h">${esc(shortArch(a))}</span>`).join('') +
    `</th><th>instruction</th><th>${state.showAllMods ? noun + 's' : 'differing ' + noun + 's'}</th></tr>`;
  let rows = diff.rows;
  if (filt) rows = rows.filter(r => r.token.toUpperCase().includes(filt));
  if (pres) rows = rows.filter(presencePred(pres));
  // One group per carrier instruction; a token carried by several opcodes is listed
  // under each. '—' collects rows with no opcode attribution.
  const map = new Map();
  const seen = new Set();
  for (const r of rows) {
    const ops = (r.opcodes && r.opcodes.length) ? r.opcodes : ['—'];
    for (const op of ops) {
      if (insFilt && !op.toUpperCase().includes(insFilt)) continue;
      const g = map.get(op);
      if (g) g.push(r); else map.set(op, [r]);
      seen.add(r);
    }
  }
  const opsSorted = [...map.keys()].sort((a, b) =>
    a === '—' ? 1 : b === '—' ? -1 : a.localeCompare(b));
  bk.groups = map;
  const isOpen = op => bk.open.all ? !bk.open.set.has(op) : bk.open.set.has(op);
  const shownOps = opsSorted.slice(0, bk.limit);
  const parts = [];
  for (const op of shownOps) {
    const g = map.get(op);
    const open = isOpen(op);
    parts.push(vocabGroupRowHtml(op, g, open, bk.field, noun));
    if (open) for (const r of g) parts.push(vocabTokenRowHtml(r, bk.linked, op));
  }
  // Chunked incremental append — real DOM in slices. Chunks GROW geometrically:
  // every append re-lays-out the whole table, so fixed-size slices are quadratic.
  const gen = ++bk.gen;
  bk.busy = true;
  const t0 = performance.now();
  const tbody = tbl.querySelector('tbody');
  tbody.innerHTML = '';
  let at = 0, chunk = 4000;
  const step = () => {
    if (gen !== bk.gen) return;                 // superseded render
    const end = Math.min(at + chunk, parts.length);
    tbody.insertAdjacentHTML('beforeend', parts.slice(at, end).join(''));
    armPendingModifierWitnesses(tbody);
    at = end;
    chunk *= 4;
    if (at < parts.length) requestAnimationFrame(step);
    else {
      bk.busy = false;
      (window.__vocabRenderMs = window.__vocabRenderMs || {})[bk.tbl] =
        { ms: Math.round(performance.now() - t0), rows: parts.length };
    }
  };
  step();
  showMore(bk.more, opsSorted.length > shownOps.length &&
    `show more (${opsSorted.length - shownOps.length} more instructions)`,
    () => { bk.limit += 2000; renderVocab(); });
  return { nRows: seen.size, nGroups: opsSorted.length };
}

function renderVocab() {
  const bReal = VOCAB.get('vocab'), bChains = VOCAB.get('chains'), bRsv = VOCAB.get('rsv');
  if (!bReal.diff) return;
  ensureModifierXarch();   // lazy, once; repaints the token links when it lands
  // "N on screen" counts THIS render's painted rows, so the previous render's
  // tally must not survive.
  state.modifierWitnessShown.clear();
  // 'show ALL modifiers': the FULL token union, computed lazily and cached until
  // the arch selection changes; same grouped/chunked render path.
  if (state.showAllMods && !bReal.all) {
    const deriveds = state.order.map(a => state.derived.get(a));
    for (const b of VOCAB.values()) b.all = computeVocabDiff(deriveds, b.field, true, state.xarchAdj);
  }
  const src = b => state.showAllMods ? b.all : b.diff;
  const srcReal = src(bReal), srcRsv = src(bRsv), srcChains = src(bChains);
  const filt = $('tok-filter').value.trim().toUpperCase();
  const insFilt = $('tok-ins-filter').value.trim().toUpperCase();
  const pres = $('tok-presence').value;
  // token rows explained by an absent instruction (·) hide with the same toggle as
  // the explained combination rows; "show ALL modifiers" means all
  const realOnly = s => s && !state.showReprChains && !state.showAllMods
    ? { rows: s.rows.filter(r => r.real), totalTokens: s.totalTokens, _colw: s._colw } : s;
  const realView = realOnly(srcReal);
  const real = renderVocabTable(bReal, realView, filt, insFilt, pres);
  if (realView !== srcReal) srcReal._colw = realView._colw;
  const nTokExplained = srcReal ? srcReal.rows.length - srcReal.rows.filter(r => r.real).length : 0;
  // Combination bucket: the dotted values whole. A difference here may be
  // representation, not ISA, so it is deliberately NOT mixed into the atom table.
  // Never a copy of the diff object: renderVocabTable caches column widths on it.
  const chainsView = realOnly(srcChains);
  const nChainsTotal = chainsView ? chainsView.rows.length : 0;
  const nChainsRepr = srcChains ? srcChains.rows.length - srcChains.rows.filter(r => r.real).length : 0;
  $('vocab-chains').style.display = state.showChains && nChainsTotal ? '' : 'none';
  if (state.showChains && nChainsTotal) {
    renderVocabTable(bChains, chainsView, filt, insFilt, pres);
    if (chainsView !== srcChains) srcChains._colw = chainsView._colw;
  } else {
    bChains.gen++;             // cancel any in-flight chunked append
  }
  // Reserved/??? bucket: separate de-emphasized table, hidden by default.
  const nRsvTotal = srcRsv.rows.length;
  $('vocab-rsv').style.display = state.showRsv && nRsvTotal ? '' : 'none';
  if (state.showRsv && nRsvTotal) {
    renderVocabTable(bRsv, srcRsv, filt, insFilt, pres);
  } else {
    bRsv.gen++;                // cancel any in-flight chunked append
  }
  $('tok-counters').innerHTML =
    `<b>${srcReal.totalTokens}</b> real tokens in union · ` +
    (state.showAllMods
      ? `<span class="diff">ALL ${srcReal.rows.length} token rows listed</span> (${bReal.diff.rows.length} differ somewhere) · `
      : `<span class="diff">${bReal.diff.rows.filter(r => r.real).length} (instruction, token) rows differ</span>` +
        (nTokExplained ? ` <span class="rsv-note">(${nTokExplained} more only because the instruction is absent there — ${state.showReprChains ? 'shown' : 'hidden'})</span>` : '') + ' · ') +
    `${real.nGroups} instruction${real.nGroups === 1 ? '' : 's'}` +
    ` · <span class="diff">${state.showReprChains ? nChainsTotal - nChainsRepr : nChainsTotal} combination row${nChainsTotal === 1 ? '' : 's'} differ or unverified</span>` +
    (nChainsRepr ? ` <span class="rsv-note">(${nChainsRepr} explained — oracle-covered spelling / a missing atom / a missing instruction — ${state.showReprChains ? 'shown' : 'hidden'})</span>` : '') +
    (state.xarchAdj ? '' : ` <span class="rsv-note">(no oracle adjudication artifact loaded — nothing is hidden as spelling-only)</span>`) +
    ` · <span class="rsv-note">${nRsvTotal} reserved/??? row${nRsvTotal === 1 ? '' : 's'} ${state.showRsv ? 'below' : 'hidden'}</span>` +
    `<span id="modifier-witness-counter"></span>`;
  updateModifierWitnessCounter();
}

/* Delegated group expand/collapse: one listener per tbody, zero per row. */
function vocabGroupToggle(b, tr) {
  const op = tr.dataset.op;
  const wasOpen = b.open.all ? !b.open.set.has(op) : b.open.set.has(op);
  if (b.open.all) b.open.set[wasOpen ? 'add' : 'delete'](op);
  else b.open.set[wasOpen ? 'delete' : 'add'](op);
  // Mid-chunked-append the DOM is a partial snapshot, so in-place row surgery could
  // orphan rows across a chunk boundary — fall back to a full re-render.
  if (b.busy) { renderVocab(); return; }
  tr.classList.toggle('open', !wasOpen);
  tr.querySelector('.caret').textContent = wasOpen ? '▸' : '▾';
  tr.querySelector('.row-toggle').setAttribute('aria-expanded',String(!wasOpen));
  if (wasOpen) {
    let n = tr.nextElementSibling;
    while (n && n.classList.contains('vtok')) { const x = n; n = n.nextElementSibling; x.remove(); }
  } else {
    const rows = (b.groups && b.groups.get(op)) || [];
    tr.insertAdjacentHTML('afterend', rows.map(r => vocabTokenRowHtml(r, b.linked, op)).join(''));
    armPendingModifierWitnesses(tr.parentElement);
  }
}
for (const b of VOCAB.values())
  $(b.tbl).querySelector('tbody').addEventListener('click', e => {
    const tr = e.target.closest('tr.vgrp');
    if (tr && !e.target.closest('a')) vocabGroupToggle(b, tr);
  });
function setVocabExpandAll(on) {
  for (const b of VOCAB.values()) {
    b.open = { all: on, set: new Set() };
    b.limit = on ? Infinity : 400;
  }
  $('tok-expand-all').textContent = on ? 'collapse all' : 'expand all';
  renderVocab();
}
$('tok-expand-all').addEventListener('click', () => setVocabExpandAll(!VOCAB.get('vocab').open.all));
const vocabFilterReset = () => {
  for (const b of VOCAB.values()) if (!b.open.all) b.limit = 400;
  renderVocab();
};
$('tok-filter').addEventListener('input', vocabFilterReset);
$('tok-ins-filter').addEventListener('input', vocabFilterReset);
$('tok-presence').addEventListener('change', vocabFilterReset);
$('tok-rsv').addEventListener('change', e => { state.showRsv = e.target.checked; renderVocab(); });
$('tok-chains').addEventListener('change', e => { state.showChains = e.target.checked; renderVocab(); });
$('tok-chains-repr').addEventListener('change', e => { state.showReprChains = e.target.checked; renderVocab(); });
$('tok-all').addEventListener('change', e => { state.showAllMods = e.target.checked; vocabFilterReset(); });

// The matrix hugs its columns; the card bleeds out of the content column only by
// the measured deficit (centered, capped by --bleed-max). Horizontal scroll
// engages only when even the full bleed cannot fit, and becomes a bounded two-axis
// scrollport so the thead stays sticky against the port.
function syncMatrixScroll() {
  const wrap = $('matrix-scroll'), tbl = $('matrix-tbl'), card = $('matrix-card');
  card.style.setProperty('--bleed-need', '0px');   // measure un-bled first
  wrap.classList.remove('h-scroll');
  const deficit = tbl.scrollWidth - wrap.clientWidth;
  if (deficit > 0) card.style.setProperty('--bleed-need', Math.ceil(deficit / 2) + 'px');
  wrap.classList.toggle('h-scroll', tbl.scrollWidth > wrap.clientWidth + 1);
}
window.addEventListener('resize', () => requestAnimationFrame(syncMatrixScroll));

// The sticky table headers sit under the variable-height sticky controls bar —
// track its real height into --ctl-h.
const syncCtlHeight = () =>
  document.documentElement.style.setProperty('--ctl-h', $('controls').offsetHeight + 'px');
// Updating --ctl-h can add a scrollbar and reflow the controls. Finish
// delivering the resize before another layout changes their height.
new ResizeObserver(() => requestAnimationFrame(syncCtlHeight)).observe($('controls'));
syncCtlHeight();

init();
