// The instruction detail panel: the atlas or the Encoding lab, the variant header and its tables.
import { mountAtlas } from '../atlas.js?v=atlas_v1';
import { VARIANT_CATALOG_ROWS, escapeHtml, isPlaceholderToken, lifecycle, loadRw, lsGet, lsSet, offSentence,
  placeholderKind, state } from './core.js';
import { buildOpHash, buildPtxHash, ensurePtxCorr, fetchJson, followNavHash, insnHere, labInsn, labShown, opDrawerOpen,
  markTabs, postJson, pushNav, refreshOpDrawerChrome, replaceNav, setInsn, setPendingHashIc, switchView } from './nav.js';
import { defaultVariantKey, isSynthKey, renderEmptyState, renderSidebar, selectOp } from './arch.js';
import { sizeRowWindow, updateAttestForVariant, updateF2fpForVariant } from './evidence.js';
import { bindCollapsibles, bindModifierGroupsOnce, bindModifierLandscapeHover, bindVariantMatrix,
  collectVariantGroups, colorizedSample, ensureAttestObserved, ensureFlagCompat, renderDescription,
  renderMergedKeys, renderModifierGroups, renderModifierLandscape, renderModifierSurface,
  renderVariantMatrix, restoreMatrixState } from './modifiers.js';
import { buildSearchHash, exactHeadPattern, mnemonicPattern, stripSassDecoration } from './corpus.js';
import { bindModcomboPanel, renderModcomboPanel } from './modcombo.js';
import { buildTimingHash, renderCoStat, renderSuspicionBadge, renderVariantSamples } from './ptx.js';
import { branchTargetLawText, witnessChannelNotice } from './fields.js';
import { carryDecodeCapture, renderBitLayout } from './bitedit.js';
import { bitEditorQuery, captureDecodeState, decodeCaptureHasContent } from './decode.js';

// The atlas (atlas.js over /api/atlas) reads an opcode; renderDetail's per-variant panel is the Encoding
// lab, where every ic: link lands. The choice sticks (state.detailMode, and localStorage detailMode when
// storage allows); an ic: link overrides it for its own opcode only.
let atlasCtl = null;
function detailMode() {
  if (state.referenceOnly || !state.selectedOp) return 'atlas';
  if (state.labOverride && state.labOverride === state.selectedOp) return 'lab';
  return (state.detailMode || lsGet('detailMode')) === 'lab' ? 'lab' : 'atlas';
}
function atlasShown() {
  // The drawer usually opens the Encoding Lab. In reference mode it shows the same Atlas as Browse.
  if (opDrawerOpen()) return !!state.referenceOnly;
  return state.view === 'browse' && detailMode() === 'atlas';
}
// The Instruction Atlas page's tab: Encoding Lab while the lab shows there, or, with no instruction yet, while the
// reader's choice is the lab, so the instruction picked next opens in it; Instruction Atlas otherwise.
function labTabLit() {
  if (state.referenceOnly || state.view !== 'browse') return false;
  return state.selectedOp ? detailMode() === 'lab' : (state.detailMode || lsGet('detailMode')) === 'lab';
}
// The Encoding Lab tab, on the Instruction Atlas page: an instruction the atlas shows opens in the lab as the atlas's own
// "▤ Encoding lab" button opens it, on the atlas's combination; otherwise the reader's choice turns to the lab.
function openLabTab() {
  const button = atlasShown() && state.selectedOp && document.querySelector('#atlasHost .at-btn.at-lab');
  if (button) button.click();
  else setDetailMode('lab', state.selectedVariant);
}
// `moved` false: only the word landed, which ends no hand-over waiting for it.
function atlasSelectionChanged(r, moved = true) {
  if (!lifecycle.alive) return;
  state.atlasParts = r;
  if (moved) lifecycle.advance('labOpen');
  const vk = viewerVk(r.formVk), here = r.op === state.selectedOp && r.arch === (state.arch || state.archPrimary) && !r.held;
  // Out of sight it gives its word to a lab on its older one, on bits built for want of one, or on none, of the same
  // variant; never over the lab's own bits or the reader's, nor while a link is about to reset the page.
  const p = insnHere(), own = p?.by && !(r.word && p.untouched && !p.seed);
  const gives = !own && state.atlasRoute?.op !== r.op
    && (!labShown() || (vk === state.selectedVariant && r.word && r.word !== p?.hex));
  if (here && (atlasShown() || gives)) {
    if (vk) state.selectedVariant = vk;
    setInsn(vk && r.word ? { arch: r.arch, op: r.op, vk, hex: r.word } : null);
    // The lab was drawn on an older word: redraw it when it opens next.
    markLabStale();
    if (labShown()) {
      document.querySelector('#detailModebar .dm-flash')?.remove();
      syncDetailMode();
    }
  }
  if (here) sayNoWord();
  replaceNav();
}
function ensureAtlas() {
  if (atlasCtl) return atlasCtl;
  atlasCtl = mountAtlas(document.getElementById('atlasHost'), {
    parent: lifecycle,
    navigate: atlasNavigate,
    onState: atlasSelectionChanged,
    // The architecture manifest can finish after we mount the map.
    get referenceOnly() { return state.referenceOnly; },
    get openLab() { return state.referenceOnly ? null : openLabFrom; },
    corpusHref: (arch, head) => buildSearchHash(exactHeadPattern(head), arch),
    crossHref: r => (r.head ? buildPtxHash('sass', r.head) : r.ptx ? buildPtxHash('ptx', r.ptx) : null),
    timingHref: (arch, op) => buildTimingHash(arch, op),
    exampleCounts: arch => {
      const counts = state.archList?.find(a => a.arch === arch)?.counts;
      return counts?.example_heads ? { ...counts, href: buildSearchHash('', arch) } : null;
    },
    follow: followNavHash,
  });
  return atlasCtl;
}
// The SASS Checker (asmpanel.js) reads its lines in the atlas, so it brings the Instruction Atlas page in atlas mode
// on screen. The atlas, or null while the instruction drawer covers it.
function showAtlasForPanel() {
  if (state.view !== 'browse') { switchView('browse'); pushNav(); }
  // The page's mode for this visit, not detailMode(): with no opcode chosen that says atlas whatever is saved.
  if (state.detailMode !== 'atlas' || state.labOverride) setDetailMode('atlas', null, true);
  return atlasShown() ? ensureAtlas() : null;
}
function markLabStale() {
  const panel = document.getElementById('detailPanel');
  if (panel) panel.dataset.labStale = '1';
}
function viewerVk(vk) {
  return (vk && (state.synthAlias?.get(vk) || state.mergedInto?.get(vk)?.into)) || vk;
}
// The atlas's page while it is this SM's and opcode's, and no link is about to reset it.
function atlasPage() {
  const arch = state.arch || state.archPrimary, sel = atlasCtl && state.atlasRoute?.op !== state.selectedOp && atlasCtl.labSelection();
  return sel && sel.op === state.selectedOp && sel.arch === arch ? sel : null;
}
// It is on this variant with no word (yet), so the lab's own bits are not the page's instruction.
function atlasWordless() {
  const sel = atlasPage();
  return sel && !sel.ic && viewerVk(sel.vk) === state.selectedVariant ? sel : null;
}
// The page's instruction is the atlas's word where another opcode's took its place meanwhile. Returns its variant.
function takeAtlasWord() {
  const sel = insnHere() ? null : atlasPage();
  if (sel && sel.ic) setInsn({ arch: sel.arch, op: sel.op, vk: viewerVk(sel.vk), hex: sel.ic });
  return sel ? viewerVk(sel.vk) : insnHere()?.vk;
}
function sayNoWord() {
  const here = insnHere(), sel = labShown() && (!here || here.untouched) ? atlasWordless() : null;
  const says = sel && sel.noWord ? noWordNote(sel) : null;
  // A note that says it already may say more.
  if (says && !document.querySelector('#detailModebar .dm-flash')?.textContent.startsWith(says)) labNote(says, 'info', state.selectedVariant);
}
function noWordNote(sel) {
  return `The atlas's line has no word, because ${sel.noWord}. These are the Encoding lab's own starting bits.`;
}
function atlasNavigate(r) {
  const cur = state.arch || state.archPrimary;
  const parts = !r.op ? [] : [r.pins && r.pins.length ? 'm:' + r.pins.map(encodeURIComponent).join(',') : null,
    r.ops && r.ops.length ? 'o:' + r.ops.map(encodeURIComponent).join(',') : null,
    r.form ? 'f:' + encodeURIComponent(r.form) : null,
    r.ptx ? 'p:' + encodeURIComponent(r.ptx) : r.head != null ? 'h:' + encodeURIComponent(r.head) : null,
    r.hyp ? 'hyp:1' : null].filter(Boolean);
  if (r.arch && r.arch !== cur) {
    location.hash = '#arch:' + encodeURIComponent(r.arch) + (r.op ? '/' + encodeURIComponent(r.op) + parts.map(p => '/' + p).join('') : '/view:browse');
    return;
  }
  if (r.op) {
    if (state.opList.some(o => o.name === r.op)) {
      if (parts.length || r.op !== state.selectedOp) setInsn(null);
      if (parts.length) state.atlasRoute = { op: r.op, arch: cur, pins: r.pins || [], ops: r.ops || [], form: r.form || null,
        ptx: r.ptx || null, head: r.head != null ? r.head : null, hyp: !!r.hyp };
      selectOp(r.op, !r.replace);
    }
    return;
  }
  openInstructionMap();
}
// All instructions: Browse with no opcode, the atlas's map in either mode. An ic: link's lab override ends here.
function openInstructionMap() {
  state.selectedOp = null;
  state.labOverride = null;
  renderSidebar();
  clearDetailPanel();
  document.getElementById('detailPanel')?.scrollTo(0, 0);
  pushNav();
}
// The drawer shows this panel on other views, so the lab drops the last opcode.
function clearDetailPanel(paint = true) {
  const di = document.getElementById('detailInner');
  if (di) di.innerHTML = '<div class="empty-state" id="emptyStateMsg"><h2>Select an opcode</h2><p id="emptyStateSub"></p></div>';
  if (paint) renderEmptyState();
}
// `keep`: the reader's saved choice stays (the SASS Checker shows the atlas without choosing it for them).
function setDetailMode(mode, vk, keep = false) {
  state.detailMode = mode;
  if (!keep) lsSet('detailMode', mode);
  state.labOverride = null;
  if (mode === 'lab' && vk && vk !== state.selectedVariant) { state.selectedVariant = vk; markLabStale(); }
  syncDetailMode();
  replaceNav();
}

// The atlas's "Encoding lab" hands over labSelection() ({arch, op, vk, head, mods, decl, opWrites}) or a
// bare variant key. With modifiers or writes, /api/modcombo_synth (or /api/witness for operand
// modifiers only) builds bits that print them, the writes land on them, and the lab's decode checks the
// result. A failure says so and opens the variant's own bits, silently when the reader asked for nothing
// (`opChosen` false). A seen combination the builder cannot encode takes a corpus line's bits
// (corpusWord). A reply the reader moved on from is dropped. With `ic`, the word the atlas shows, the lab opens on
// exactly those bits; the rest is for a line the atlas has no word of its own for.

function openLabFrom(sel) {
  const seq = lifecycle.advance('labOpen');
  const arch = state.arch || state.archPrimary, op = state.selectedOp, archSeq = lifecycle.version('archSwitch');
  const vk = typeof sel === 'string' ? sel : (sel && sel.vk) || null;
  const labVk = viewerVk(vk);
  const mods = sel && Array.isArray(sel.mods) ? sel.mods.filter(Boolean) : [];
  const writes = sel && Array.isArray(sel.opWrites) ? sel.opWrites : [];
  document.querySelector('#detailModebar .dm-flash')?.remove();
  const current = () => seq === lifecycle.version('labOpen') && archSeq === lifecycle.version('archSwitch')
    && (state.arch || state.archPrimary) === arch && state.selectedOp === op && atlasShown();
  if (sel && sel.wait) return sel.wait.then(lifecycle.guard(() => (current() ? openLabFrom(ensureAtlas().labSelection()) : null)));
  const own = sel && typeof sel.ic === 'string' && /^[0-9a-f]{32}$/.test(sel.ic) ? BigInt('0x' + sel.ic) : null;
  if (own !== null && vk && (!sel.arch || sel.arch === arch) && (!sel.op || sel.op === op)) {
    openLabWithBits(labVk, own, { ...sel, opDropped: sel.built ? sel.opDropped : [], corpus: null, stallMoved: false },
      sel.built ? headExtras(sel.built, mods) : []);
    return null;
  }
  if (!vk || (!mods.length && !writes.length) || (sel.arch && sel.arch !== arch) || (sel.op && sel.op !== op)) {
    markLabStale();
    setDetailMode('lab', labVk);
    return null;
  }
  const refused = d => Object.assign(new Error(!d || !d.ok ? (d && d.error) || 'refused'
    : d.verdict ? d.verdict + (d.reason ? ': ' + d.reason : '') : 'no verified encoding'), { off: offSentence(d) });
  const word = mods.length
    ? postJson('/api/modcombo_synth', { arch, vk, mods, oracle: false }, 15000).then(lifecycle.guard(d => {
      if (d && d.ok && d.verdict === 'routed' && d.ic_hex) return { hex: d.ic_hex, text: d.text };
      throw refused(d);
    })).catch(lifecycle.guard(err => sel.decl || !sel.head || !current() ? Promise.reject(err)
      : corpusWord(arch, vk, sel.head, writes).then(lifecycle.guard(w => ({ ...w, why: err.message })), lifecycle.guard(() => Promise.reject(err)))))
    : postJson('/api/witness', { vk, arch }, 15000).then(lifecycle.guard(d => {
      if (d && d.ok && d.matched && d.ic_hex) return { hex: d.ic_hex, text: d.schema_sass };
      throw refused(d);
    }));
  return word.then(lifecycle.guard(w => {
    const written = applyIcWrites(BigInt('0x' + w.hex), writes);
    if (written === null) throw new Error('an operand-modifier write falls outside the 128 bits');
    const ic = legalStall(written);
    if (current()) openLabWithBits(labVk, ic, { ...sel, stallMoved: ic !== written, corpus: w.why || null },
      headExtras(w.text, mods));
  })).catch(lifecycle.guard(err => {
    if (!current()) return;
    markLabStale();
    setDetailMode('lab', labVk);
    // nvdisasm off on a shared studio is no failure: its sentence, as plain information.
    if (!sel.noWord && (mods.length || sel.opChosen !== false))
      labNote(err.off ? `${err.off} Showing the variant's own bits.`
        : `Could not build bits for ${sel.head || op} on ${labVk} (${err.message}); showing the variant's own bits.`,
        err.off ? 'info' : 'warn', labVk);
  }));
}
// Pinned at mount like an ic: link, so no witness seed races it. The builder sets only the carriers the
// asked tokens need, so the others may print more (`extras`).
function openLabWithBits(vk, ic, sel, extras) {
  state.detailMode = 'lab';
  lsSet('detailMode', 'lab');
  state.labOverride = null;
  state.selectedVariant = vk;
  markLabStale();
  setPendingHashIc(ic);
  try { syncDetailMode(); }
  finally { setPendingHashIc(null); }
  if (!sel.ic) setInsn({ ...labInsn(ic), untouched: true });
  replaceNav();
  const head = sel.head || state.selectedOp, say = sel.noWord ? [noWordNote(sel)] : [];
  if (extras && extras.length) say.push(`Asked for ${head}; these bits also print ${extras.map(t => '.' + t).join(' ')}.`);
  if (sel.decl) say.push(`${head} is a hypothesis: the nvdisasm line under Decode says whether it is real.`);
  if (sel.corpus) say.push(`The builder could not encode ${head} (${sel.corpus}); they are a corpus line's bits.`);
  const dropped = Array.isArray(sel.opDropped) ? sel.opDropped : [];
  if (dropped.length) say.push(`Left out ${dropped.join('; ')}.`);
  if (sel.stallMoved) say.push('Stall set to 1: a chosen .reuse needs raw yield 1, which stall 0 or 12-15 cannot carry.');
  if (say.length) labNote(say.join(' '), 'info', vk);
}
// Raw yield 1 cannot be encoded with stall 0 or 12-15 (nvdisasm rejects the word; sass_sched/api.py
// packs the same fields), so a write that sets yield moves such a stall to 1.
function legalStall(ic) {
  if (((ic >> 109n) & 1n) === 0n) return ic;
  const st = Number((ic >> 105n) & 0xfn);
  return st === 0 || st >= 12 ? (ic & ~(0xfn << 105n)) | (1n << 105n) : ic;
}
// `LDG.E.EF.ENL2 R0, [R2.U32]` with E and ENL2 asked gives ['EF']. Operand modifiers are not in the head.
function headExtras(text, mods) {
  const words = String(text || '').trim().split(/\s+/);
  const head = words[0] && words[0].startsWith('@') ? words[1] : words[0];
  const want = new Set((mods || []).map(t => String(t).toUpperCase()));
  return String(head || '').replace(/;$/, '').split('.').slice(1).filter(t => t && !want.has(t.toUpperCase()));
}
function lineHead(text) {
  const words = String(text || '').replace(/;/g, ' ').trim().split(/\s+/);
  return (words[0] && words[0].startsWith('@') ? words[1] : words[0]) || '';
}
// A seen combination the builder cannot encode (66 of 2,360 seen head/form pairs on sm_103a) still has
// corpus rows: the first line whose head is exactly `head` and whose bits, with `writes` laid on, route
// back to `vk` gives {hex, text}. nvdisasm's text decides the head; our decoder may print another.
function corpusWord(arch, vk, head, writes) {
  // The plain head keeps the index's fast path (an escaped regex scans the whole corpus: seconds).
  const url = `/api/search?q=${encodeURIComponent(head)}&arch=${encodeURIComponent(arch)}&limit=20&examples=20`;
  return fetchJson(url, 10000).then(lifecycle.guard(d => {
    const lines = [];
    for (const r of (d && d.results) || [])
      for (const ex of r.examples || [])
        if (Array.isArray(ex) && lineHead(ex[1]) === head && /^0x[0-9a-f]{32}$/i.test(ex[2]) && lines.length < 32) {
          const laid = applyIcWrites(BigInt(ex[2]), writes);
          if (laid !== null) lines.push({ hex: ex[2].slice(2), text: ex[1], laid: '0x' + legalStall(laid).toString(16).padStart(32, '0') });
        }
    if (!lines.length) throw new Error('no corpus line prints it');
    return postJson('/api/decode_batch', { arch, hex: lines.map(l => l.laid) }, 10000).then(lifecycle.guard(b => {
      const rows = (b && b.results) || [];
      const i = rows.findIndex(x => x && x.matched && x.vk === vk);
      if (i < 0 || !lines[i]) throw new Error(`no corpus line of it routes to ${vk}`);
      return { hex: lines[i].hex, text: lines[i].text };
    }));
  }));
}
// Each write is [[[start, len], ...], value], the value spread LSB-first across the windows
// (tools/modcombo.py `_write`). null when a write does not fit the word.
function applyIcWrites(ic, writes) {
  for (const w of writes || []) {
    if (!Array.isArray(w) || !Array.isArray(w[0])) return null;
    let value;
    try { value = BigInt(w[1]); } catch { return null; }
    if (value < 0n) return null;
    let off = 0n;
    for (const win of w[0]) {
      const start = Array.isArray(win) ? win[0] : NaN, len = Array.isArray(win) ? win[1] : NaN;
      if (!Number.isInteger(start) || !Number.isInteger(len) || start < 0 || len < 1 || start + len > 128) return null;
      const mask = (1n << BigInt(len)) - 1n;
      ic = (ic & ~(mask << BigInt(start))) | (((value >> off) & mask) << BigInt(start));
      off += BigInt(len);
    }
  }
  return ic;
}
// Leaving the lab or opening another variant drops the note (syncDetailChrome).
function labNote(text, kind, vk) {
  const bar = document.getElementById('detailModebar');
  if (!bar) return;
  let n = bar.querySelector('.dm-flash');
  if (!n) {
    n = document.createElement('span');
    n.setAttribute('role', 'status');
    bar.appendChild(n);
  }
  n.className = 'dm-flash ' + (kind === 'warn' ? 'warn' : 'info');
  n.dataset.vk = vk || '';
  n.dataset.drawer = String(opDrawerOpen());
  n.textContent = text;
  syncDetailChrome();
}
function syncDetailChrome() {
  const panel = document.getElementById('detailPanel');
  if (!panel) return;
  const on = atlasShown();
  panel.classList.toggle('atlas-on', on);
  let bar = document.getElementById('detailModebar');
  if (!bar) {
    bar = document.createElement('div');
    bar.id = 'detailModebar';
    bar.className = 'detail-modebar';
    bar.innerHTML = '<button type="button" class="dm-atlas">◆ Back to the atlas</button>'
      + '<span class="dm-note">Encoding lab: one variant, bit by bit</span>';
    lifecycle.listen(bar.querySelector('.dm-atlas'), 'click', () => setDetailMode('atlas'));
    panel.insertBefore(bar, panel.firstChild);
  }
  const drawer = opDrawerOpen(), inline = state.view === 'browse' && !drawer, note = bar.querySelector('.dm-flash');
  const keep = note && !on && (inline || drawer) && note.dataset.vk === state.selectedVariant && note.dataset.drawer === String(drawer);
  if (note && !keep) note.remove();
  // In the drawer the bar is only its note.
  bar.hidden = on || !(inline || keep);
  for (const e of bar.querySelectorAll('.dm-atlas, .dm-note')) e.hidden = !inline;
  markTabs();
}
function syncDetailMode() {
  syncDetailChrome();
  const panel = document.getElementById('detailPanel');
  if (!panel) return;
  if (atlasShown()) {
    const ctl = ensureAtlas();
    const arch = state.arch || state.archPrimary;
    const r = state.atlasRoute;
    state.atlasRoute = null;
    const route = r && r.op === state.selectedOp && r.arch === arch ? r : null;
    // Until the atlas publishes, the address keeps the route it was given.
    if (route) state.atlasParts = route;
    else if (state.atlasParts?.op !== state.selectedOp || state.atlasParts.arch !== arch) state.atlasParts = { arch, op: state.selectedOp, pins: [], ops: [] };
    if (opDrawerOpen()) refreshOpDrawerChrome();
    if (state.selectedOp) ctl.show(arch, state.selectedOp, route, state.referenceOnly ? null : insnHere());
    else ctl.showMap(arch);
  } else if (state.selectedOp && !state.referenceOnly) {
    // A lab drawn out of sight is drawn again, so that it opens on the page's instruction or writes it.
    const unread = labShown() && !insnHere();
    if (unread) takeAtlasWord();
    if (unread || panel.dataset.labStale === '1') {
      panel.dataset.labStale = '';
      renderDetail();
    }
    sayNoWord();
  }
}

// The register table can be larger than the schema itself. Only the lab's
// variant matrix and the bit editors need it. Fetch once for those consumers
// and let the reader work on the instruction while its annotations arrive.
let pendingRw = null;
function requestRegisterTable() {
  if (state.rwAnn || state.referenceOnly || !state.schema) return null;
  const {arch, schema} = state;
  if (pendingRw?.schema === schema) return pendingRw.promise;
  const promise = loadRw(arch).then(lifecycle.guard(data => {
    if (!data || state.arch !== arch || state.schema !== schema) return false;
    state.rwAnn = data;
    if (state.selectedOp && !atlasShown()) renderDetail(true);
    return true;
  })).finally(() => {
    if (pendingRw?.promise === promise) pendingRw = null;
  });
  pendingRw = {schema, promise};
  return promise;
}

function renderDetail(keepEditor = false) {
  const op = state.opList.find(o => o.name === state.selectedOp);
  if (!op) return;
  if (atlasShown()) {
    const panel = document.getElementById('detailPanel');
    if (panel) panel.dataset.labStale = '1';
    syncDetailMode();
    return;
  }
  if (state.referenceOnly) return;   // Changing tabs must not load a hidden lab.
  requestRegisterTable();
  syncDetailChrome();
  const vkey = state.selectedVariant || defaultVariantKey(op) || op.variants[0].key;
  const v = op.variants.find(vv => vv.key === vkey) || op.variants[0];
  const detail = document.getElementById('detailInner');
  const bitHost = document.getElementById('detailBitlayout');
  const editorSections = ['.decode-section', '[data-collapse-key="layout"]', '#fieldEditorGroup'];
  const retained = keepEditor && bitHost?._bitLayoutState?.v.key === v.key
    ? editorSections.map(selector => detail.querySelector(selector)) : [];
  const focused = document.activeElement;
  if (retained.length && detail.contains(focused) && focused.matches('input, select, textarea')
      && !retained.some(section => section.contains(focused))) {
    const arch = state.arch;
    lifecycle.listen(focused, 'blur', () => {
      if (state.arch === arch && state.selectedVariant === v.key) renderDetail(true);
    }, { once: true });
    return;
  }
  if (opDrawerOpen()) refreshOpDrawerChrome();

  const prevWrap = document.querySelector('.variant-matrix-wrap');
  const keepMatrix = (prevWrap && prevWrap.dataset.op === op.name) ? {
    top: prevWrap.scrollTop, left: prevWrap.scrollLeft,
    sortKey: prevWrap.dataset.sortKey, sortDir: prevWrap.dataset.sortDir,
    filter: (prevWrap.closest('.variant-catalog-section') || prevWrap) .querySelector('.mx-filter')?.value || '',
  } : null;

  const matrixHtml = renderVariantMatrix(op, vkey);

  // The variant's sample, its registers renumbered and its placeholders marked (the readout below decodes
  // the actual instruction). Its own mnemonic finds this form in Corpus Search, beside the opcode's examples.
  const sample = colorizedSample(v);
  const examples = buildSearchHash(mnemonicPattern(op.name), state.arch);
  const sampleMnemonic = stripSassDecoration(v.sample_disasm).split(/\s+/, 1)[0];
  const findInCorpusBtn = sampleMnemonic && sampleMnemonic !== op.name && !sampleMnemonic.split('.').some(isPlaceholderToken)
    ? `<a class="sample-corpus-btn" href="${escapeHtml(buildSearchHash(exactHeadPattern(sampleMnemonic), state.arch))}" `
      + `title="Find every use of ${escapeHtml(sampleMnemonic)} in Corpus Search">Find ${escapeHtml(sampleMnemonic)}</a>` : '';
// "R x2" = read as a 64-bit pair. Role "none" on a register kind is a schema-suspicion flag, shown as a dim empty set.
  const rwRec = state.rwAnn ? state.rwAnn[vkey] : null;
  const operands = (v.operands || []).map((o, i) => {
    const a = rwRec?.operands?.[i];
    let rwBadge = '';
    if (a && a.n > 0) {
      if (a.role !== 'none') {
        const dis = a.disagree ? `, ${a.disagree} disagree` : '';
        const src = rwRec.source === 'synth' ? 'Synthetic oracle probe (nvdisasm -plr, rw_synth), no corpus rows'
          : `Corpus evidence n=${a.n}${dis} (sass_rw classifier)`;
        const varies = Number.isFinite(a.width_min) &&
          Number.isFinite(a.width_max) && a.width_min !== a.width_max;
        const wnote = varies ? `; register width varies ×${a.width_min}-${a.width_max} across ` +
            `this variant's modifier combos (width-selecting modifiers like .64/.128)` : '';
        const wsuf = rwWidthSuffix(a);
        rwBadge = `<span class="op-rw" data-role="${a.role}"` +
          `${rwRec.source === 'synth' ? ' data-src="synth"' : ''} ` +
          `title="${src}${wnote}">` +
          `${a.role}${wsuf ? ` ${wsuf}` : ''}</span>`;
      } else if (/^(R|UR|P|UP)$/.test(o.kind || '')) {
        rwBadge = `<span class="op-rw" data-role="none" ` +
          `title="Live register printed, but no classifier activity in ` +
          `${a.n} corpus rows (sass_rw): suspect encoded register ` +
          `operand">∅</span>`;
      }
    } else if (a && a.sent > 0 && /^(R|UR|P|UP)$/.test(o.kind || '')) {
      rwBadge = `<span class="op-rw" data-role="none" ` +
        `title="Always a sentinel (RZ/PT) in ${a.sent} corpus rows: ` +
        `the encoded register field is never exercised">∅</span>`;
    }
// A PC-relative displacement is not a plain immediate.
    const bt = o.branch_target;
    const btBadge = bt ? `<span class="op-bt${bt.offset_when ? ' op-bt-cond' : ''}">` +
        `PC-rel${bt.offset_when ? ' ·cond' : ''}</span>` : '';
    return `<div class="op-item">
      <span class="op-idx">[${o.index}]</span>
      <span class="op-kind" data-kind="${o.kind}">${o.kind || '?'}</span>${rwBadge}${btBadge}
    </div>`;
  }).join('');

  const branchLawHtml = (v.operands || []).filter(o => o.branch_target).map(o => `<div class="bt-law">
      <span class="bt-law-tag">branch target</span>
      <span class="bt-law-op">[${o.index}] ${escapeHtml(o.kind || '?')}</span>
      <code class="bt-law-expr">${escapeHtml(branchTargetLawText(o.branch_target))}</code>
      ${o.branch_target.offset_when ? '<span class="bt-law-cond" title="The bias applies only while the ' +
          'condition holds (P3 ratchet `offset_when`). Hover the displacement ' +
          'bits in Layout (0–127) to see which branch the current encoding ' +
          'selects.">conditional</span>' : ''}
    </div>`).join('');

  const modGroupsHtml = renderModifierGroups(op, v);

  const samplesHtml = renderVariantSamples(v);

  const vmMode = state.variantCatalogRows || VARIANT_CATALOG_ROWS;
  const routingTxt = formatRoutingText(v) || '(none — decodes apart by other machinery: operand structure, reserved bits, value routing)';
// The innerHTML wipe destroys the painted Decode readout: carry it across, dimmed, instead of flashing.
  const prevDecodeCap = !retained.length && captureDecodeState(
    document.getElementById('detailDecodeReadout'));
  carryDecodeCapture(decodeCaptureHasContent(prevDecodeCap) ? prevDecodeCap : null);
  const html = `
    <div class="op-header">
      <span class="op-name">${op.name}</span>
      ${renderDescription(op.name)}
      <span class="op-class">${op.category}</span>
      ${renderStructuralBadge(op.name)}
    </div>
    ${renderStructuralNote(op.name)}
    <div class="sample-line">
      ${sample ? `<code class="sample-sass">${sample}</code>` : ''}
      <code>Variant ${escapeHtml(vkey)}</code>
      ${findInCorpusBtn}<a class="sample-corpus-btn" href="${escapeHtml(examples)}">Find ${escapeHtml(op.name)} examples</a>
      ${synthProvenanceChip(v)}<span class="att-verdict-pill" id="attVerdictPill" data-vk="${escapeHtml(vkey)}" hidden></span></div>
    <nav class="detail-jumps" aria-label="Instruction sections">
      <button type="button" data-detail-jump="#instructionTiming">Timing</button>
      <button type="button" data-detail-jump=".decode-section">Decode</button>
      <button type="button" data-detail-jump="#f2fpSection" hidden>F2FP</button>
      <button type="button" data-detail-jump="[data-collapse-key='layout']">Layout</button>
      <button type="button" data-detail-jump="#fieldEditorGroup">Fields</button>
      <button type="button" data-detail-jump=".variant-catalog-section">Variants</button>
      <button type="button" data-detail-jump="#variantDetailGroup">Modifiers</button>
    </nav>
    <details class="section" id="instructionTiming">
      <summary>Timing and pipeline</summary>
      <div class="timing-values"></div>
    </details>
    <div class="section decode-section" data-nocollapse>
      <h3>Decode <span class="sec-sub">current encoding · nvdisasm comparison</span></h3>
      <div class="detail-decode-readout" id="detailDecodeReadout"></div>
    </div>
    <div class="section f2fp-section" data-collapse-key="f2fp" id="f2fpSection" hidden>
      <h3>F2FP layer model <span class="sec-sub">Layer 2 alias · Layer 1 axes · ILLEGAL / COUPLED / ALIAS / ELIDED</span></h3>
      <div id="f2fpBox" hidden></div>
    </div>
    <div class="section" data-collapse-key="layout">
      <h3>Layout (0–127)<a class="bitmap-open-link" href="#${state.arch ? 'arch:' + encodeURIComponent(state.arch) + '/' : ''}${encodeURIComponent(op.name)}/view:bits">⧉ bit map (all variants)</a></h3>
      <div id="detailBitlayout"></div>
    </div>
    <div class="section-group" id="fieldEditorGroup" data-collapse-key="field-editor">
      <div class="section-group-head"><h3>Edit fields</h3></div>
      <div class="section-group-body"><div class="detail-field-editor" id="detailFieldEditor"></div></div>
    </div>
    <div class="section variant-catalog-section" data-collapse-key="variant-catalog">
      <h3>Encoding variants <span class="sec-sub">${op.variants.length}</span></h3>
      ${op.variants.length > 8 ? `<button type="button" class="catalog-expand" data-catalog="variants" aria-expanded="${vmMode === 'all'}">${vmMode === 'all' ? 'Use scroll window' : 'Expand all rows'}</button>` : ''}
      ${matrixHtml}
      <div class="variant-operands variant-operand-strip">
        <div class="op-list">${operands || '<div class="op-item"><span class="v">—</span></div>'}</div>
        ${branchLawHtml}
      </div>
    </div>
    <div class="section-group" id="variantDetailGroup" data-collapse-key="modifier-catalog">
      <div class="section-group-head"><h3>Modifiers</h3></div>
      <div class="section-group-body">
        <div class="modifier-catalog-slot" data-modifier-catalog>
          ${renderModifierLandscape(op)}
        </div>
      </div>
    </div>
    ${renderModcomboPanel(op, vkey)}
    ${isStructuralSass(op.name) ? '' :
      (renderPtxCorrelation(op.name) || `<div class="section ptx-corr-section" id="ptxCorrForOp">
      <h3>PTX forms that compile to this opcode <span class="px-total px-corr-loading">loading…</span></h3>
    </div>`)}
    <div class="section-group" data-collapse-key="advanced-info">
      <div class="section-group-head"><h3>Advanced</h3></div>
      <div class="section-group-body">
        <div class="section mod-value-tables" data-collapse-key="mod-value-tables">
          <h3>Value tables <span class="sec-sub">per-group encodings of this variant</span></h3>
          <div data-modifier-groups>${modGroupsHtml}</div>
        </div>
        ${samplesHtml}
        <div class="adv-routing" data-adv-routing title="variant_bit windows beyond the primary opcode that route ${escapeHtml(v.key)} apart from its same-opcode siblings">routing: ${escapeHtml(routingTxt)}</div>
        ${renderModifierSurface(op, v)}
        ${renderMergedKeys(op)}
      </div>
    </div>
  `;
  if (retained.length) {
    // Keep the live sections attached: moving a focused input fires blur and would commit its draft.
    const fresh = document.createElement('div'); fresh.innerHTML = html;
    for (const node of [...detail.childNodes]) if (!retained.includes(node)) node.remove();
    let anchor = 0;
    for (const node of [...fresh.children]) {
      if (anchor < editorSections.length && node.matches(editorSections[anchor])) { anchor++; continue; }
      detail.insertBefore(node, retained[anchor] || null);
    }
  } else detail.innerHTML = html;
  showResults(detail.querySelector('#instructionTiming'), state.arch, vkey, op.name);
  detail.querySelectorAll('[data-detail-jump]').forEach(button => {
    button.onclick = lifecycle.guard(() => {
      const section = detail.querySelector(button.dataset.detailJump);
      if (!section) return;
      if (section.tagName === 'DETAILS') section.open = true;
      if (section.dataset.collapseKey) { state.collapsedSections.delete(section.dataset.collapseKey); section.classList.remove('sec-collapsed'); section.querySelector('.section-toggle')?.setAttribute('aria-expanded', 'true'); }
      section.tabIndex = -1;
      section.scrollIntoView({ block: 'start' });
      section.focus({ preventScroll: true });
    });
  });
// Only the correlation section re-renders when the lazy fetch lands, so scroll and expanded groups survive.
  if (!state.ptxCorr) {
    ensurePtxCorr().then(lifecycle.guard(() => {
      const slot = document.getElementById('ptxCorrForOp');
      if (slot && state.selectedOp === op.name) {
        const html = renderPtxCorrelation(op.name);
        if (html) {
          const wrap = document.createElement('div');
          wrap.innerHTML = html;
          slot.replaceWith(wrap.firstChild);
          bindCollapsibles(document.getElementById('detailInner'));
        }
      }
    }));
  }
  bindModifierLandscapeHover(document.getElementById('detailInner'));
  document.querySelectorAll('#detailInner .modcombo-panel') .forEach(p => bindModcomboPanel(p));
  sizeRowWindow(document.querySelector('.mod-cat-scroll'));
  bindVariantMatrix(op);
  if (keepMatrix) restoreMatrixState(keepMatrix);
  bindModifierGroupsOnce();
  bindCollapsibles(document.getElementById('detailInner'));
  updateAttestForVariant(vkey);
  updateF2fpForVariant(vkey);
  if (!retained.length) {
  renderBitLayout(document.getElementById('detailBitlayout'), v,
                  document.getElementById('detailDecodeReadout'),
                  document.getElementById('detailFieldEditor'));
  } else {
    const notice = bitHost.querySelector('.witness-channel-warn');
    const message = witnessChannelNotice(false, state.witnessDefaults, state.witnessDefaultsStatus);
    // nvdisasm kept off on a shared studio is information, never a warning: a notice drawn before the status
    // came in becomes the plain one (app/bitedit.js bitEditorShellHtml), and one drawn off stays.
    if (notice && message && state.witnessDefaultsStatus === 'off') {
      notice.textContent = message;
      notice.classList.add('off');
      notice.removeAttribute('title');
    } else if (!notice || !notice.classList.contains('off')) {
      if (notice && message) notice.textContent = '⚠ ' + message;
      else notice?.remove();
    }
  }
  ensureFlagCompat(op);
  ensureAttestObserved(op);
  document.querySelectorAll('.sample-row.clickable').forEach(row => {
    lifecycle.listen(row, 'click', () => {
      const hex = row.dataset.ic;
      if (!hex) return;
      const box = document.getElementById('detailBitlayout');
      if (box && box._setIc) {
        box._setIc(hex);
        box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    });
  });
}

// Address sub-types get distinct families: [R], [R+UR] and [UR+I] encode differently.
function operandKindFamily(kind) {
  if (!kind) return 'other';
  if (kind === 'R') return 'r';        // [R]
  if (kind === 'RI') return 'ri';      // [R+I]
  if (kind === 'RUR') return 'rur';    // [R+UR]
  if (kind === 'RURI') return 'ruri';  // [R+UR+I]
  if (kind === 'UR') return 'ur';      // [UR]
  if (kind === 'URI') return 'uri';    // [UR+I]
  if (kind === 'P') return 'p';
  if (kind === 'UP') return 'up';
  if (kind === 'I' || kind === 'FI') return 'i';
  if (kind.startsWith('SNF')) return 'snf';
  if (kind.startsWith('c[') || kind.startsWith('cx[')) return 'c';
  if (kind.startsWith('desc') || kind.startsWith('gdesc') || kind.startsWith('idesc')) return 'desc';
  if (kind.startsWith('tmem')) return 'desc';
  if (kind.startsWith('a[')) return 'desc';
  if (['D', 'AD', 'B', 'PC', 'SR', 'SM', 'SB', 'SBSET', 'TEX', 'SWZ'].includes(kind)) return 'attr';
  return 'other';
}

// Single-bit parts are skipped: `0x0` is a substring of nearly everything.
function variantOpcodeHexTokens(v) {
  const out = new Set();
  const add = (f) => {
    if (!f || !Number.isInteger(f.value) || !(f.len >= 4)) return;
    const role = f.role == null ? 'opcode' : String(f.role);
    if (role !== 'opcode' && !role.startsWith('opcode_')) return;
    out.add('0x' + (f.value >>> 0).toString(16));
  };
  add(v.opcode);
  for (const p of (v.opcode_parts || [])) add(p);
  return [...out];
}

// A separate blob: folded into the substring blob, `0` and `x` matched every opcode.
function isOpcodeHexQuery(q) { return q.length >= 2 && /^(?:0x)?[0-9a-f]+$/.test(q); }

function variantHexBlob(v) { return variantOpcodeHexTokens(v).join(' '); }

function variantSearchBlob(v) {
  const parts = new Set([String(v.key || ''), String(v.ins_key || '')]);
  for (const t of (v.modifier_tokens || [])) parts.add(String(t));
  for (const f of (v.flags || [])) parts.add(String(f.name));
  if (Array.isArray(v.constant_modifiers)) for (const t of v.constant_modifiers) parts.add(String(t));
  for (const c of (v.conditional_modifiers || [])) if (c.token) parts.add(String(c.token));
  for (const { g } of collectVariantGroups(v)) {
    if (g.role) parts.add(String(g.role));
    for (const n of Object.values(g.values || {})) { if (n && !placeholderKind(n)) parts.add(String(n)); }
  }
  for (const o of (v.operands || [])) {
    if (o.kind) parts.add(String(o.kind));
    for (const eg of (o.extra_modifier_groups || [])) {
      for (const n of Object.values(eg.values || {})) { if (n && !placeholderKind(n)) parts.add(String(n)); }
    }
  }
  return [...parts].join(' ').toLowerCase();
}

function fmtCount(n) {
  n = Number(n);
  if (!Number.isFinite(n) || n <= 0) return '—';
  if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(n >= 1e4 ? 0 : 1) + 'k';
  return String(n);
}

function routingParts(vv) { return (vv.opcode_parts || []).filter(p => p.role !== 'opcode'); }

// As 'b73=1, b74-75=2'; '' without routing bits.
function formatRoutingText(vv) {
  return routingParts(vv).map(p => {
    const b = p.len === 1 ? `b${p.start}` : `b${p.start}-${p.start + p.len - 1}`;
    return `${b}=${p.value}`;
  }).join(', ');
}

// Runs of >=4 bits render as 'a-b': 72,73,74,75,91 -> '72-75,91'.
function formatBitRuns(bits) {
  const s = [...new Set((bits || []).map(Number))].sort((a, b) => a - b);
  const out = [];
  let i = 0;
  while (i < s.length) {
    let j = i;
    while (j + 1 < s.length && s[j + 1] === s[j] + 1) j++;
    if (j - i >= 3) out.push(`${s[i]}-${s[j]}`);
    else for (let k = i; k <= j; k++) out.push(String(s[k]));
    i = j + 1;
  }
  return out.join(',');
}

function formatBitWindows(windows) {
  const bits = [];
  for (const w of windows || []) {
    const st = Array.isArray(w) ? w[0] : w?.start;
    const ln = Array.isArray(w) ? w[1] : w?.len;
    for (let b = 0; b < (ln || 0); b++) bits.push(st + b);
  }
  return formatBitRuns(bits);
}

function fmtBitsRange(f) {
  if (!f.bitsList) return formatBitWindows([[f.start, f.len]]);
  return '{' + formatBitWindows(f.bitsList) + '}';
}

// Matrix R/W grammar: '+' write-only, '!' read+write, none read-only; 'xN' register width, 'xa-b' when it
// varies across modifier combos; '(x)' wraps optional operands.
function rwPrefix(role) { return role === 'W' ? '+' : role === 'RW' ? '!' : ''; }

// Absent bounds use the majority width.
function rwWidthSuffix(a) {
  if (!a) return '';
  const min = Number.isFinite(a.width_min) ? a.width_min : a.width;
  const max = Number.isFinite(a.width_max) ? a.width_max : a.width;
  if (!Number.isFinite(max) || max <= 1) return '';
  if (min === max) return `×${max}`;
  return `×${min}-${max}`;
}

// Parens compose around the rw prefix ('(+P)').
function rwMatrixCell(kind, a, emit) {
  const active = !!(a && a.n > 0 && a.role && a.role !== 'none');
  const rw = active ? a.role : '';
  let text = active ? rwPrefix(a.role) + escapeHtml(kind) + rwWidthSuffix(a) : escapeHtml(kind);
  if (emit === 'nonsentinel' || emit === 'nonzero') text = `(${text})`;
  return { text, rw };
}

// The catalog record aggregates a whole variant (MOV x1-2); the decoded dotted opcode picks the exact state.
function rwExactState(rwRec, sassText) {
  if (!rwRec || !sassText) return null;
  const body = stripSassDecoration(sassText);
  const opcode = body ? body.split(/\s+/, 1)[0] : '';
  if (!opcode) return null;
  const raw = rwRec.states?.[opcode];
  if (raw) {
    if (!Array.isArray(raw)) return raw;
    return { operands: raw.map(a => {
      if (!a) return null;
      const lo = a[1], hi = a.length > 2 ? a[2] : a[1];
      return { role: a[0], width: hi, width_min: lo, width_max: hi,
               n: 1, disagree: 0 };
    }) };
  }
// Constant variants omit the state map: their aggregate is exact.
  if (!rwRec.states && (rwRec.operands || []).every(a => !a ||
      !Number.isFinite(a.width_min) || !Number.isFinite(a.width_max) ||
      a.width_min === a.width_max)) return { operands: rwRec.operands || [] };
  return null;
}

function variantRecordByKey(vkey) {
  if (!vkey) return null;
  for (const op of state.opList || []) {
    const hit = (op.variants || []).find(v => v.key === vkey);
    if (hit) return hit;
  }
  return null;
}

function paintExactRwRow(scope, routedVk, sassText) {
  const row = bitEditorQuery(scope, '#decodedRw');
  if (!row) return;
  // The reader may change a register, modifier or variant before the fetch
  // finishes. Only the most recent decode still belongs to this row.
  const reading = row._reading = {};
  if (routedVk && sassText && !state.rwAnn) {
    requestRegisterTable()?.then(lifecycle.guard(ready => {
      if (ready && row.isConnected && row._reading === reading) paintExactRwRow(scope, routedVk, sassText);
    }));
  }
  const rwRec = routedVk && state.rwAnn ? state.rwAnn[routedVk] : null;
  const exact = rwExactState(rwRec, sassText);
  const variant = variantRecordByKey(routedVk);
  const value = row.querySelector('.decoded-value');
  if (!exact || !value) { row.hidden = true; return; }
  const chips = (exact.operands || []).map((a, i) => {
    if (!a || !a.role || a.role === 'none') return '';
    const operand = (variant?.operands || [])[i] || {};
    const kind = operand.kind || `op${i}`;
    const cell = rwMatrixCell(kind, a, operand.emit);
    return `<span class="exact-rw-chip" data-role="${escapeHtml(cell.rw)}" ` +
      `title="Operand [${i}] for these exact modifier bits. + written · ! read+written · plain read · ×N register width">` +
      `<span class="exact-rw-idx">[${i}]</span>${cell.text}</span>`;
  }).filter(Boolean);
  if (!chips.length) { row.hidden = true; return; }
  value.innerHTML = chips.join(' ');
  row.hidden = false;
}

function synthDonorKey(vv) {
  const sk = vv?.source_key;
  if (!sk || sk === vv.key) return null;
  const own = vv.opcode?.value;
  if (own == null) return null;
  return String(sk).split('.')[0] !== String(own) ? sk : null;
}

// A record whose source_key names another opcode inherited the donor's gold_rows: asterisk it and sort
// as 0 so transplants stop outranking evidenced siblings.
function goldCellHtml(vv) {
  const n = vv.gold_rows || 0;
  const donor = synthDonorKey(vv);
  if (donor && n > 0) {
    return {
      html: `<td class="mx-gold mx-gold-inherited" title="${n.toLocaleString()} gold rows inherited at mint from donor ${escapeHtml(donor)}, a different opcode: evidence for the donor's form, not rows of this variant">${fmtCount(n)}*</td>`,
      sort: 0,
    };
  }
// A positive count the current corpus cannot reproduce must not wear witnessed pixels.
  const cov = state.perVariantCov ? state.perVariantCov[vv.key] : undefined;
  if (n > 0 && state.perVariantCov && (cov?.total || 0) === 0) {
    return {
      html: `<td class="mx-gold mx-gold-unwitnessed" title="${n.toLocaleString()} gold rows claimed at learning time, but the current corpus audit holds 0 rows for this variant. A stamp that cannot be re-witnessed today, not evidence (W3-class: a populated field, not witnessed rows). Sorts as 0.">${fmtCount(n)}†</td>`,
      sort: 0,
    };
  }
  return {
    html: `<td class="mx-gold"${n >= 1e3 ? ` title="${n.toLocaleString()} gold rows"` : ''}>${fmtCount(n)}</td>`,
    sort: n,
  };
}

function synthProvenanceChip(vv) {
  if (!vv || !isSynthKey(vv.key)) return '';
  const donor = synthDonorKey(vv);
  const sk = vv.source_key;
  const tip = donor
    ? `Synthesized schema entry, a cross-opcode transplant: cloned from donor ${donor}, a different opcode (the learner rewrote only the opcode field and oracle-verified it). Inherited fields (gold rows, samples) describe the donor's form. Corpus rows can still route here (see the evidence column).`
    : sk && sk !== vv.key
      ? `Synthesized schema entry, minted from same-opcode template ${sk}: the learner made this routing node rather than naming it from a real corpus row. Corpus rows can still route here (see the evidence column).`
      : 'Synthesized schema entry: the learner made this routing node rather than naming it from a real corpus row. Corpus rows can still route here (see the evidence column). Routing-identical synth twins of real variants are folded into them.';
  return `<span class="mx-synth" title="${escapeHtml(tip)}">synth</span>`;
}

// The variant's own key: a source_key can name a dead variant whose stale row seeds a word that routes elsewhere.
function bitSampleKey(v) { return v.key || v.source_key; }

// Keep in sync with `_STRUCTURAL_SASS_HEADS` in tools/build_ptx_correlation_from_cubins.py.
const STRUCTURAL_SASS_ROOTS = new Set([
  'BSSY', 'BSYNC', 'ENDCOLLECTIVE', 'BREAK', 'BRX', 'BRXU', 'BPT',
]);

function isStructuralSass(opName) {
  if (!opName) return false;
  const root = opName.split('.', 1)[0];
  return STRUCTURAL_SASS_ROOTS.has(root);
}

function renderStructuralBadge(opName) {
  if (!isStructuralSass(opName)) return '';
  return `<span class="op-structural-badge">compiler-only</span>`;
}

function renderStructuralNote(opName) {
  if (!isStructuralSass(opName)) return '';
  const explain = {
    BSSY:         'Allocates a reconvergence barrier (divergent-branch bookkeeping). ptxas emits it around conditional blocks.',
    BSYNC:        'Synchronises on a reconvergence barrier previously allocated by BSSY.',
    ENDCOLLECTIVE:'Marks the end of a collective SASS region.',
    BREAK:        'Breaks out of a divergent region (pair of BSSY/BSYNC scope).',
    BRX:          'Indexed / jump-table branch. Emitted from multi-way `@p bra` PTX chains — one BRX subsumes many PTX branches, so no 1:1 PTX source exists.',
    BRXU:         'Uniform variant of BRX.',
    BPT:          'Breakpoint. Not reachable from any PTX instruction.',
  };
  const root = opName.split('.', 1)[0];
  const msg = explain[root] || '';
  return `<div class="op-structural-note">
    <strong>Compiler-inserted scaffolding.</strong> This opcode has no
    counterpart in the PTX ISA — ptxas synthesises it to implement control-flow
    structure, not as a translation of any single PTX instruction. ${msg}
    That's why the <em>PTX forms that compile to this opcode</em> section below
    is empty (by design, not missing data).
  </div>`;
}

// `direction` 'sass-side' puts PTX in the name column.
function renderPtxSubRow(ptx, sass, cnt, direction) {
  const co = renderCoStat(ptx, sass);
  const warn = renderSuspicionBadge(ptx, sass);
  let nameHtml;
  if (direction === 'sass-side') {
    nameHtml = `<span class="px-sub-name">${escapeHtml(ptx)}</span>`;
  } else {
    const base = sass.split('.', 1)[0];
    const hasOp = state.opList.some(o => o.name === base);
    nameHtml = hasOp ? `<a class="px-sub-name px-sub-link" href="${buildOpHash(base)}">${escapeHtml(sass)}</a>`
      : `<span class="px-sub-name">${escapeHtml(sass)}</span>`;
  }
  return `<div class="px-sub-row" data-ptx="${escapeHtml(ptx)}" data-sass="${escapeHtml(sass)}">${nameHtml}${co}${warn}<span class="px-sub-cnt">${cnt.toLocaleString()}</span></div>`;
}

function aggregatePtxForSass(opName) {
  const corr = state.ptxCorr;
  if (!corr) return { agg: null, keys: [], totalHits: 0 };
  const keys = Object.keys(corr.sass_to_ptx || {});
  const directMatch = corr.sass_to_ptx[opName];
  const prefixMatches = keys.filter(k => k === opName ||
    k === opName + '.' || k.startsWith(opName + '.'));
  if (!directMatch && !prefixMatches.length) return { agg: null, keys: [], totalHits: 0 };
  const agg = {};
  const addFrom = src => { if (src) for (const [p, c] of Object.entries(src)) agg[p] = (agg[p] || 0) + c; };
  if (directMatch) addFrom(directMatch);
  for (const k of prefixMatches) addFrom(corr.sass_to_ptx[k]);
  const totalHits = Object.values(agg).reduce((a, b) => a + b, 0);
  return { agg, keys: [opName, ...prefixMatches], totalHits };
}

// ptxas-verified lowerings: ground truth, unlike the statistical correlation, so they cover rare ops real
// kernels never emit.
function aggregateOracleForSass(opName) {
  const oracle = state.ptxCorr?.oracle;
  if (!oracle || !oracle.sass_to_ptx) return [];
  const map = oracle.sass_to_ptx;
  const heads = Object.keys(map).filter(k => k === opName || k.startsWith(opName + '.'));
  const seen = new Set();
  const out = [];
  for (const h of heads) {
    for (const e of (map[h] || [])) {
      const key = JSON.stringify([e.ptx, e.sass]);
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(e);
    }
  }
  out.sort((a, b) => (a.ptx || '').length - (b.ptx || '').length);
  return out;
}

function archChips(archs) {
  if (!archs || !archs.length) return '';
  return '<span class="arch-chips">' +
    archs.map(a => `<span class="arch-chip">${escapeHtml(a)}</span>`).join('') +
    '</span>';
}

// Provenance, not verdict: absence is absence of probe evidence. -sm_x = the arch has an oracle tier but no
// probe verified this form; empty-set sm_x = the arch contributed zero oracle records.
let _oraNoData = { src: null, set: new Set() };
function oracleNoDataArchs() {
  const oracle = state.ptxCorr?.oracle || null;
  if (_oraNoData.src === oracle) return _oraNoData.set;
  const seen = new Set();
  for (const side of ['sass_to_ptx', 'ptx_to_sass']) {
    for (const recs of Object.values(oracle?.[side] || {})) {
      if (!Array.isArray(recs)) continue;
      for (const r of recs) for (const a of ((r && r.archs) || [])) seen.add(a);
    }
  }
  const all = Object.keys(oracle?.meta?.archs || {});
  _oraNoData = { src: oracle, set: new Set(all.filter(a => !seen.has(a))) };
  return _oraNoData.set;
}
function archChipsVs(archs, allArchs) {
  if (!allArchs || !allArchs.length) return archChips(archs);
  const have = new Set(archs || []);
  const noData = oracleNoDataArchs();
  const unprobed = allArchs.filter(a => !have.has(a) && !noData.has(a));
  const gap = allArchs.filter(a => !have.has(a) && noData.has(a));
  const withData = allArchs.length - gap.length;
  const title = `ptxas-verified on ${have.size}/${withData} arches with oracle data.`
    + (unprobed.length ? ` No probe evidence on ${unprobed.join(', ')}, which is not evidence ptxas lacks it there.` : '')
    + (gap.length ? ` ${gap.join(', ')}: zero oracle records artifact-wide, a data gap that says nothing about ptxas.` : '');
  const gapChips = gap.map(a => `<span class="arch-chip arch-chip-nodata">∅${escapeHtml(a)}</span>`).join('');
  let body;
  if (!unprobed.length) {
    body = `<span class="arch-chip arch-chip-all">all ${withData} SMs${gap.length ? ' with data' : ''}</span>` + gapChips;
  } else if (unprobed.length <= 3) {
    body = `<span class="arch-chip arch-chip-count">${have.size}/${withData}</span>`
      + unprobed.map(a => `<span class="arch-chip arch-chip-missing">−${escapeHtml(a)}</span>`).join('') + gapChips;
  } else {
    body = `<span class="arch-chip arch-chip-count">${have.size}/${withData}</span>`
      + (archs || []).map(a => `<span class="arch-chip">${escapeHtml(a)}</span>`).join('') + gapChips;
  }
  return `<span class="arch-chips" title="${escapeHtml(title)}">${body}</span>`;
}

// ptxas's register choice is arbitrary, so registers are dimmed. Input must be HTML-escaped.
function dimRegs(escapedSass) {
  return escapedSass.replace(/\b(R\d+|UR\d+|P\d+|UP\d+|RZ|URZ|PT|UPT)\b/g,
    '<span class="ora-reg">$1</span>');
}

function renderOracleSection(forms) {
  if (!forms || !forms.length) return '';
  const ORACLE_TOP = 5;
  const allArchs = Object.keys(state.ptxCorr?.oracle?.meta?.archs || {})
    .sort((a, b) => parseInt(a.replace(/\D+/g, ''), 10) - parseInt(b.replace(/\D+/g, ''), 10) || a.localeCompare(b));
  const row = e => `<div class="ora-row" title="${e.bytes ? 'Encoding ' + escapeHtml(e.bytes) + '. ' : ''}Register numbers are ptxas's arbitrary pick in a one-instruction compile; only the form matters.">
      <code class="ora-ptx">${escapeHtml(e.ptx)}</code>
      <span class="ora-arrow">→</span>
      <code class="ora-sass">${dimRegs(escapeHtml(e.sass))}</code>
      ${archChipsVs(e.archs, allArchs)}
    </div>`;
  const top = forms.slice(0, ORACLE_TOP).map(row).join('');
  const tail = forms.slice(ORACLE_TOP);
  const tailHtml = tail.length
    ? `<details class="ptx-more"><summary>+${tail.length} more verified form${tail.length===1?'':'s'}</summary>
         <div class="ora-list ptx-more-body">${tail.map(row).join('')}</div></details>` : '';
  return `<div class="ora-section">
    <div class="ora-head"><span class="ora-badge" title="From the ptxas enumerator oracle: ptxas accepted this single PTX instruction and lowered it to exactly this SASS. Ground truth, not statistics.">✓ ptxas-verified</span>
      <span class="ora-sub">${forms.length} exact single-instruction lowering${forms.length===1?'':'s'}</span></div>
    <div class="ora-list">${top}${tailHtml}</div>
  </div>`;
}

function renderPtxCorrelation(opName) {
  const corr = state.ptxCorr;
  if (!corr) return '';
  const { agg, keys, totalHits } = aggregatePtxForSass(opName);

  // Oracle forms cover rare ops with no statistical correlation and must still render.
  const oracleForms = aggregateOracleForSass(opName);
  const oracleHtml = renderOracleSection(oracleForms);

  if (!agg) {
    if (!oracleForms.length) return '';
    return `<div class="section ptx-corr-section" id="ptxCorrForOp">
    <h3>PTX forms that compile to this opcode</h3>
    <div class="ptx-caption">no statistical kernel correlation captured — showing ptxas-verified ground-truth lowerings only</div>
    ${oracleHtml}
  </div>`;
  }

  const sorted = Object.entries(agg).sort((a, b) => b[1] - a[1]);
  const TOP_N = 8;
  const top = sorted.slice(0, TOP_N);
  const tail = sorted.slice(TOP_N);

  // The same representative dotted key the click handler uses.
  const sassKey = corr.sass_to_ptx[opName] ? opName : (keys.find(k => k !== opName && corr.sass_to_ptx[k]) || opName);

  const buildRow = ([ptx, cnt]) =>
    renderPtxSubRow(ptx, sassKey, cnt, 'sass-side');

  const topHtml = top.map(buildRow).join('');
  const tailHtml = tail.length
    ? `<details class="ptx-more"><summary>+${tail.length} more PTX form${tail.length===1?'':'s'}</summary>
         <div class="ptx-more-body">${tail.map(buildRow).join('')}</div>
       </details>` : '';

  const meta = corr.meta || {};
  // The corpus pools several arches; meta.archs mixes suffixed and unsuffixed forms.
  const archList = meta.archs ? [...new Set(Object.keys(meta.archs).filter(a => a && a !== '?').map(a => a.replace(/a$/, '')))].sort() : [];
  const archNote = archList.length > 1 ? ` across ${archList.join(' / ')}` : '';
  const caption = meta.processed
    ? `aggregated from ${meta.processed.toLocaleString()} cubins${archNote} compiled with nvcc --generate-line-info · click any row for example groups`
    : 'click any row for example groups';

  return `<div class="section ptx-corr-section" id="ptxCorrForOp">
    <h3>PTX forms that compile to this opcode<span class="px-total">${totalHits.toLocaleString()} hits</span></h3>
    <div class="ptx-caption">${caption}</div>
    <div class="px-sub">${topHtml}${tailHtml}</div>
    ${oracleHtml}
  </div>`;
}

// Where and how the values were measured: the census's GPU, last batch and date, and each axis's conditions.
function measuredProvenance(result, meta = {}) {
  const parts = [];
  if (meta.gpu) parts.push(`Measured on ${meta.gpu}`);
  if (meta.batch) parts.push(`batch ${meta.batch}${meta.date ? ` (${meta.date})` : ''}`);
  const solo = result.throughput || result.throughput_records?.[0];
  if (solo) parts.push(`cadence: ${solo.n_warps ?? 1} warp, block ${solo.block ?? '?'}`
    + `${Number.isFinite(solo.r2) ? `, r² ${solo.r2}` : ''}${solo.quality ? `, ${solo.quality}` : ''}`);
  const sat = result.saturated || result.saturated_records?.[0];
  if (sat) parts.push(`throughput: ${sat.n_warps ?? '?'} warps, block ${sat.block ?? '?'}`);
  const pair = result.latency_pairs?.[0];
  if (pair?.method) parts.push(`latency: ${pair.method}`);
  return parts.join(' · ');
}

function showResults(section, arch, vk, base) {
  section.addEventListener('toggle', async () => {
    if (!section.open || section.dataset.loaded) return;
    const body = section.querySelector('.timing-values');
    section.dataset.loaded = '1';
    body.textContent = 'Loading…';
    try {
      const data = await fetchJson('api/measured?' + new URLSearchParams({arch, vk, base}));
      if (!section.isConnected) return;
      if (!data.ok) throw Error();
      const result = data.per_arch?.[arch] || {};
      body.textContent = '';
      const write = text => {
        const line = document.createElement('div');
        line.textContent = text;
        body.append(line);
      };
      if (!result.pipe?.fallback && result.pipe?.classify?.status === 'ok' && result.pipe?.attributed)
        write('Pipeline · ' + result.pipe.attributed);
      for (const key of ['throughput', 'saturated']) {
        const forms = result[key + '_records'] || [result[key]];
        for (const form of forms) {
          if (!form) continue;
          const label = forms.length > 1 ? form.text + ' · ' : '';
          if (key === 'throughput' && Number.isFinite(form.cyop))
            write(label + 'Issue cadence · ' + form.cyop + ' cycles/instruction');
          if (key === 'saturated' && Number.isFinite(form.occ_ops_per_cy))
            write(label + 'Throughput · ' + form.occ_ops_per_cy + ' instructions/SM/cycle');
        }
      }
      const pairs = new Set();
      for (const p of result.latency_pairs || []) {
        if (p.consumer_class && Number.isFinite(p.latency_cy))
          pairs.add(`${p.producer_op} to ${p.consumer_class} · ${p.latency_cy} cycles`);
      }
      if (pairs.size) write('Opcode latency');
      pairs.forEach(write);
      if (!body.hasChildNodes()) write('No timing values for this selection.');
      else write(measuredProvenance(result, data.meta?.[arch]));
    } catch {
      body.textContent = 'Timing unavailable. Close and open to retry.';
      delete section.dataset.loaded;
    }
  });
}

export { atlasCtl, atlasShown, atlasWordless, showAtlasForPanel, bitSampleKey, clearDetailPanel, detailMode, fmtBitsRange, fmtCount,
  formatBitWindows, formatRoutingText, goldCellHtml, isOpcodeHexQuery, labTabLit, markLabStale, openInstructionMap, openLabTab,
  operandKindFamily, paintExactRwRow, renderDetail, rwMatrixCell, rwWidthSuffix, setDetailMode, syncDetailMode, synthDonorKey,
  sayNoWord, synthProvenanceChip, takeAtlasWord, variantHexBlob, variantOpcodeHexTokens, variantSearchBlob, viewerVk };
