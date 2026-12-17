// Decoded lines: token diffs, cross-SM decodes, sample notes and field option context.
import { decodeHexChunk, hexPairHint, parseHexBlob } from '../hex.mjs';
import { IC_BITS, escapeHtml, lifecycle, lsGet, lsRemove, lsSet, offSentence, placeholderKind, state } from './core.js';
import { buildOpHash, buildViewHash, copyWithFlash, decodeRequests, opLinkTarget, openOpDrawer, postJson,
  switchView } from './nav.js';
import { archBody, displayArch, selectOp } from './arch.js';
import { renderDetail } from './detail.js';
import { attestAvailable, ensureAttestHex, renderAttestDecodeRow } from './evidence.js';
import { flagCompatFor, operandLayout } from './modifiers.js';
import { openKernelInSearch } from './corpus.js';
import { demangleShort } from './results.js';
import { renderBitLayout } from './bitedit.js';
import { SASS_PRED_TEST_RE, SASS_REAL_REG_TEST_RE, SASS_REG_AND_ZERO_RE, stripSassGuard } from './sass_tokens.js';

// LCS over tokens so an inserted token shifts the rest in step. `???N` tokens are naming gaps (legal values
// with no recovered mnemonic).
function markUnnamedTokensHtml(escapedHtml) {
  return escapedHtml.replace(/\?\?\?(\d+)/g,
    '<span class="unnamed-token" title="Unnamed modifier value: a naming gap with no recovered spelling, not verified modifier text">???$1</span>');
}

function diffSassHtml(ourText, nvText) {
  const tokenize = (s) => (s || '').match(/\s+|[A-Za-z0-9_.$@!\[\]]+|[^\s]/g) || [];
  const a = tokenize(ourText), b = tokenize(nvText);
  const sig = (t) => /^\s+$/.test(t) ? null : t;
  const A = a.map(sig), B = b.map(sig);
  const n = A.length, m = B.length;
  const dp = Array.from({ length: n + 1 }, () => new Int32Array(m + 1));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--)
      dp[i][j] = (A[i] !== null && A[i] === B[j]) ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
  const keepA = new Array(n).fill(false), keepB = new Array(m).fill(false);
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (A[i] === null) { keepA[i] = true; i++; continue; }
    if (B[j] === null) { keepB[j] = true; j++; continue; }
    if (A[i] === B[j]) { keepA[i] = keepB[j] = true; i++; j++; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) i++;
    else j++;
  }
  const emit = (toks, keep) => toks.map((t, k) =>
    /^\s+$/.test(t) ? escapeHtml(t) : keep[k] ? escapeHtml(t) : `<mark class="decode-diff">${escapeHtml(t)}</mark>`).join('');
  return [emit(a, keepA), emit(b, keepB)];
}

function bitEditorQuery(scope, selector) { return scope?.querySelector(selector) || scope?._decodeHost?.querySelector(selector) || null; }

// Server time is a few ms, so a large number is the network. A request that never landed is omitted.
function decodeTimingTitle(ourMs, nvMs) {
  const bits = [];
  if (Number.isFinite(ourMs)) bits.push('our decode ' + Math.round(ourMs) + ' ms');
  if (Number.isFinite(nvMs)) bits.push('nvdisasm ' + Math.round(nvMs) + ' ms');
  return bits.length ? 'round-trip: ' + bits.join(' \u00b7 ') : '';
}

function currentDecodeText(scope) {
  const root = scope || document;
  // A decode in flight means the shown rows are the previous bits' result.
  if (root._decodePending) return '';
  const uni = bitEditorQuery(root, '#decodedUnified');
  if (uni && !uni.hidden) {
    const t = uni.querySelector('.decoded-value')?.textContent || '';
    return (t && t !== '…') ? t : '';
  }
  const our = bitEditorQuery(root, '#decodedLine');
  if (our && !our.hidden && !our.classList.contains('err')) {
    const t = our.querySelector('.decoded-value')?.textContent || '';
    return (t && t !== '…') ? t : '';
  }
  return '';
}

// Keeps the decoded block across the hidden innerHTML rebuild.
const DECODE_CAPTURE_ROWS = ['decodedUnified', 'decodedLine', 'nvdisasmLine',
  'decodedRw', 'decodedAttest', 'decodedF2fp'];

function captureDecodeState(scope) {
  const cap = { rows: {}, ctrlHidden: null, pill: null, chip: null, panel: null };
  for (const id of DECODE_CAPTURE_ROWS) {
    const row = bitEditorQuery(scope, '#' + id);
    if (!row) continue;
    cap.rows[id] = { hidden: row.hidden, className: row.className,
                     title: row.title,
                     html: row.querySelector('.decoded-value')?.innerHTML ?? null };
  }
  const ctrl = bitEditorQuery(scope, '#decodedCtrl');
  if (ctrl) cap.ctrlHidden = ctrl.hidden;
  const pill = bitEditorQuery(scope, '#decodeMatch');
  if (pill) cap.pill = { hidden: pill.hidden, text: pill.textContent, className: pill.className };
  const chip = bitEditorQuery(scope, '#routeMismatch');
  if (chip) cap.chip = { hidden: chip.hidden, text: chip.textContent, title: chip.title };
  cap.panel = (scope?._decodeHost || scope)?.querySelector?.('.cross-sm-panel') || null;
  return cap;
}

function restoreDecodeState(scope, cap) {
  if (!cap) return;
  for (const [id, r] of Object.entries(cap.rows)) {
    if (r.html == null) continue;
    const row = bitEditorQuery(scope, '#' + id);
    const val = row?.querySelector('.decoded-value');
    if (!val) continue;
    row.hidden = r.hidden;
    row.className = r.className;
    if (r.title != null) row.title = r.title;
    val.innerHTML = r.html;
  }
  const ctrl = bitEditorQuery(scope, '#decodedCtrl');
  if (ctrl && cap.ctrlHidden != null) ctrl.hidden = cap.ctrlHidden;
  const pill = bitEditorQuery(scope, '#decodeMatch');
  if (pill && cap.pill) {
    pill.hidden = cap.pill.hidden;
    pill.textContent = cap.pill.text;
    pill.className = cap.pill.className;
  }
  const chip = bitEditorQuery(scope, '#routeMismatch');
  if (chip && cap.chip) {
    chip.hidden = cap.chip.hidden;
    chip.textContent = cap.chip.text;
    chip.title = cap.chip.title;
  }
}

function decodeCaptureHasContent(cap) {
  return !!cap && Object.values(cap.rows || {}).some(r =>
    r && r.hidden === false && r.html != null && r.html !== '…');
}

function routeMismatchInfo(openVk, routedVk, donorKey) {
  if (!openVk || !routedVk || openVk === routedVk) return null;
  let title = `These exact bits route to ${routedVk}, not to the open record `
    + `${openVk}, so the decode shown is ${routedVk}'s. Typical causes: a `
    + 'shadowed synthesized record whose encodings a sibling owns, or bits ' + 'edited across a routing boundary.';
  if (donorKey) {
    title += ` This record is a cross-opcode transplant (donor ${donorKey}), `
      + 'so donor-derived encodings that route elsewhere are expected.';
  }
  return { text: `routes to ${routedVk}`, title };
}

// One batched POST per settled decode. The memo holds success shapes only (a fixed backend must answer
// correctly next time); in-flight requests dedup per key; stale responses drop on seq.
const _crossSmMemo = new Map();
const _crossSmInflight = new Map();
const CROSS_SM_MEMO_MAX = 64;

// An operational error on either side (not a semantic no-match) never enters the memo. nvdisasm off on a
// shared studio is no error: it stays off.
function crossSmMemoizable(rows) {
  return rows.every(row =>
    (row.decode == null || row.decode.error == null)
    && (row.nvdisasm == null || row.nvdisasm.error == null || offSentence(row.nvdisasm) != null));
}

// A sibling that agrees with nvdisasm but decodes to a different instruction than the browsed SM is 'match-alt'.
function crossSmVerdict(row, primarySass = null) {
  if (row.capable_decode === false) {
    return { cls: 'nodec', label: 'no schema',
             title: 'Data-only architecture: nvdisasm and corpus are available, but no ISA schema to decode against' };
  }
  const dec = row.decode || {};
  const nv = row.nvdisasm || {};
  // nvdisasm off on a shared studio: no comparison, and no error either.
  if (dec.error == null && offSentence(nv) != null) return { cls: 'off', label: '—', title: offSentence(nv) };
  // Operational failures are not verdicts: an unavailable nvdisasm must never read as "rejects".
  const decErr = dec.error != null;
  const nvErr = nv.error != null && offSentence(nv) == null;
  if (decErr || nvErr) {
    const who = decErr && nvErr ? 'both sides' : decErr ? 'our decoder' : 'nvdisasm';
    return { cls: 'error', label: '⚠ error',
             title: `${who} failed to answer on this arch (${decErr ? dec.error : nv.error}): no decode verdict, NOT a rejection` };
  }
  const our = dec.matched ? dec.sass : null;
  const nvs = nv.sass ?? null;
  const norm = (s) => (s || '').replace(/;\s*$/, '').trim();
  if (our != null && nvs != null) {
    if (norm(our) !== norm(nvs)) {
      return { cls: 'diff', label: '✗ differ', title: '' };
    }
    if (primarySass != null && norm(our) !== norm(primarySass)) {
      return { cls: 'match-alt', label: '✓ match',
               title: "Our schema decode and nvdisasm agree on this arch, but this decode DIFFERS from the browsed SM's decode of the same bits: the two SMs give these 128 bits different meanings" };
    }
    return { cls: 'match', label: '✓ match', title: '' };
  }
  if (our == null && nvs == null) {
    return { cls: 'none', label: '— neither', title: '' };
  }
  if (our == null) {
    return { cls: 'nv-only', label: 'nv only', title: '' };
  }
  return { cls: 'our-only', label: 'ours only', title: '' };
}

function crossSmRowHtml(row, primarySass = null) {
  const verdict = crossSmVerdict(row, primarySass);
  const dec = row.decode || {};
  const nv = row.nvdisasm || {};
  const nvText = nv.error != null ? null : (nv.sass ?? null);
  let ourCell;
  if (row.capable_decode === false) {
    ourCell = '<span class="xsm-noschema">no schema</span>';
  } else if (dec.error != null) {
    ourCell = `<span class="xsm-err">${escapeHtml(dec.error)}</span>`;
  } else if (!dec.matched) {
    ourCell = '<span class="xsm-miss">(no schema variant matches)</span>';
  } else { ourCell = escapeHtml(dec.sass || ''); }
  // {sass:null}: nvdisasm ran and rejected; {error}: it could not answer.
  let nvCell;
  if (offSentence(nv) != null) {
    nvCell = `<span class="xsm-off">${escapeHtml(offSentence(nv))}</span>`;
  } else if (nv.error != null) {
    nvCell = `<span class="xsm-err">${escapeHtml(nv.error)}</span>`;
  } else if (nvText == null) {
    nvCell = '<span class="xsm-miss">(nvdisasm rejects — illegal instruction)</span>';
  } else { nvCell = escapeHtml(nvText); }
  if (verdict.cls === 'diff' && dec.sass != null && nvText != null) {
    const [oh, nh] = diffSassHtml(dec.sass, nvText);
    ourCell = oh; nvCell = nh;
  }
  const vkTitle = dec.vk ? ` title="routes to ${escapeHtml(dec.vk)}"` : '';
  const pillCls = verdict.cls === 'match' ? ' match' : verdict.cls === 'match-alt' ? ' match-alt'
    : verdict.cls === 'diff' ? ' diff' : verdict.cls === 'error' ? ' err' : '';
  return `<tr class="xsm-row xsm-${verdict.cls}">` + `<td class="xsm-arch">${escapeHtml(displayArch(row.arch))}</td>`
    + `<td class="xsm-our"${vkTitle}>${ourCell}</td>` + `<td class="xsm-nv">${nvCell}</td>`
    + `<td class="xsm-verdict"><span class="decode-match-pill xsm-pill${pillCls}"${verdict.title ? ` title="${escapeHtml(verdict.title)}"` : ''}>${escapeHtml(verdict.label)}</span></td>`
    + '</tr>';
}

function crossSmPanelFor(container, create) {
  const block = bitEditorQuery(container, '#decodedUnified')?.closest('.decoded-block');
  if (!block || !block.parentElement) return null;
  let panel = block.parentElement.querySelector('.cross-sm-panel');
  if (!panel && create) {
    panel = document.createElement('div');
    panel.className = 'cross-sm-panel';
    block.insertAdjacentElement('afterend', panel);
  }
  return panel;
}

function renderCrossSmPanel(container, rows, hex) {
  const panel = crossSmPanelFor(container, true);
  if (!panel) return;
  // Different bits are never compared.
  const ps = container._primarySass;
  const primary = ps && (hex == null || ps.hex === hex) ? ps.sass : null;
  panel.innerHTML = '<div class="xsm-head" title="The same 128 bits decoded on every other known SM: our schema decode vs nvdisasm. A yellow ✓ match agrees with nvdisasm on that SM but decodes the bits to a different instruction than the SM you are browsing.">cross-SM decode</div>'
    + '<table class="xsm-table"><thead><tr><th>arch</th><th>our decode</th><th>nvdisasm</th><th></th></tr></thead>'
    + `<tbody>${rows.map(r => crossSmRowHtml(r, primary)).join('')}</tbody></table>`;
}

function removeCrossSmPanel(container) { crossSmPanelFor(container, false)?.remove(); }

function scheduleCrossSm(container, hex, seq) {
  const key = `${state.arch || ''}|${hex}`;
  const cached = _crossSmMemo.get(key);
  if (cached) { renderCrossSmPanel(container, cached, hex); return; }
  const panel = crossSmPanelFor(container, true);
  if (panel && !panel.childElementCount) { panel.innerHTML = '<div class="xsm-head">cross-SM decode — …</div>'; }
  // Generous timeout: the first request may lazy-load sibling schemas and cold-start oracle servers.
  let flight = _crossSmInflight.get(key);
  if (!flight) {
    flight = decodeRequests.crossDecode({ hex, exclude: state.arch || '' }) .finally(lifecycle.guard(() => _crossSmInflight.delete(key)));
    _crossSmInflight.set(key, flight);
  }
  flight.then(lifecycle.guard(d => {
      if (!d || !d.ok || !Array.isArray(d.rows)) return;
      if (crossSmMemoizable(d.rows)) {
        _crossSmMemo.set(key, d.rows);
        if (_crossSmMemo.size > CROSS_SM_MEMO_MAX) { _crossSmMemo.delete(_crossSmMemo.keys().next().value); }
      }
      if (!state.crossSmDecode) return;
      if (container._decodeSeqNow && seq !== container._decodeSeqNow()) return;
      renderCrossSmPanel(container, d.rows, hex);
    })).catch(lifecycle.guard(() => {}));
}

function _variantSamplePanel(container) {
  const host = container._decodeHost || container;
  let panel = host.querySelector('.variant-sample-panel');
  if (!panel) {
    panel = document.createElement('div');
    panel.className = 'variant-sample-panel';
    const block = host.querySelector('.decoded-block');
    if (block && block.parentNode) block.parentNode.insertBefore(panel, block.nextSibling);
    else container.querySelector('.bitlayout-table-wrap')?.appendChild(panel);
  }
  return panel;
}

function showVariantSampleNote(container, msg) {
  const panel = _variantSamplePanel(container);
  panel.className = 'variant-sample-panel vsp-note';
  panel.textContent = msg;
}

function showVariantSampleLink(container, d) {
  const panel = _variantSamplePanel(container);
  if (d?.source === 'schema_generated') {
    showVariantSampleNote(container, d.found
      ? 'Generated from the schema and checked with nvdisasm. Use Sample to see an observed encoding.'
      : 'No generated example is available for this variant.');
    return;
  }
  if (!d || !d.found) {
    panel.className = 'variant-sample-panel vsp-empty';
    panel.textContent = d && d.reason ? 'No corpus sample: ' + d.reason : 'No corpus instance of this variant.';
    return;
  }
  if (!d.kernel) {
    // A gold-row witness has no kernel provenance, and the bounded lookup cannot prove no kernel uses the form.
    panel.className = 'variant-sample-panel vsp-found';
    panel.innerHTML =
      `<span class="vsp-tag">corpus row</span>` +
      `<span class="vsp-meta">real encoding from the gold row corpus — this ` +
      `witness has no associated indexed kernel, so there is no program link ` +
      `for this sample</span>`;
    return;
  }
  const k = d.kernel || {};
  const name = demangleShort(k.function || '');
  const kid = k.id;
  const sizeBits = [];
  if (k.arch) sizeBits.push(escapeHtml(k.arch));
  if (k.n_sass != null) sizeBits.push(`${Number(k.n_sass).toLocaleString()} insns`);
  if (k.has_ptx) sizeBits.push('PTX');
  if (d.n_hits_in_kernel != null) sizeBits.push(`${d.n_hits_in_kernel}× this variant`);
  panel.className = 'variant-sample-panel vsp-found';
  panel.innerHTML =
    `<span class="vsp-tag">corpus sample</span>` +
    `<span class="vsp-fn" title="${escapeHtml(k.function || '')}">${escapeHtml(name)}</span>` +
    `<span class="vsp-meta">${sizeBits.join(' · ')}</span>` +
    `<span class="vsp-cubin" title="${escapeHtml(k.cubin || '')}">${escapeHtml(k.cubin_base || '')}</span>` +
    (Number.isFinite(kid)
      ? `<button class="vsp-open" data-kid="${kid}" data-arch="${escapeHtml(k.arch || '')}"${Number.isFinite(d.addr) ? ` data-addr="${d.addr}"` : ''} title="Opens Corpus search at the sampled instruction">open program →</button>`
      : '');
  const openBtn = panel.querySelector('.vsp-open');
  if (openBtn) lifecycle.listen(openBtn, 'click', () => {
    openKernelInSearch(parseInt(openBtn.dataset.kid, 10),
      openBtn.dataset.addr != null ? parseInt(openBtn.dataset.addr, 10) : undefined, openBtn.dataset.arch);
  });
}

function parseIntFlexible(s) {
  if (s == null) return null;
  s = String(s).trim().replace(/[_\s]/g, '');
  if (!s) return null;
  let m;
  if ((m = /^0x([0-9a-f]+)$/i.exec(s))) return parseInt(m[1], 16);
  if ((m = /^0b([01]+)$/i.exec(s)))    return parseInt(m[1], 2);
  if ((m = /^-?\d+$/.exec(s))) {
    const n = parseInt(s, 10);
    return Number.isFinite(n) ? n : null;
  }
  return null;
}

function pulseField(container, fieldKey) {
  if (!fieldKey) return;
  // data-shared cells are this field's window painted by an overlapping sibling.
  const sel = `[data-field="${CSS.escape(fieldKey)}"], [data-shared~="${CSS.escape(fieldKey)}"]`;
  const cells = container.querySelectorAll(sel);
  cells.forEach(el => el.classList.add('field-pulse'));
  lifecycle.timeout(() => cells.forEach(el => el.classList.remove('field-pulse')), 900);
}
function setFieldHover(container, fieldKey, on) {
  if (!fieldKey) return;
  const sel = `[data-field="${CSS.escape(fieldKey)}"], [data-shared~="${CSS.escape(fieldKey)}"]`;
  container.querySelectorAll(sel).forEach(el => { el.classList.toggle('field-hover', on); });
}

// The same key whether the group used `bits: [[s,l],...]` or `start`/`len`.
function bitsSignature(g) {
  if (Array.isArray(g.bits) && g.bits.length) return JSON.stringify(g.bits);
  if (typeof g.start === 'number' && typeof g.len === 'number') { return JSON.stringify([[g.start, g.len]]); }
  return '';
}

// All HFMA2 forms are siblings; the bits-signature separates the rest.
function mnemonicRoot(v) { return (v.ins_key || '').split('_')[0]; }

function buildSiblingSeenIndex(schema) {
  const idx = new Map();
  const add = (root, g) => {
    const sig = bitsSignature(g);
    if (!sig || !root) return;
    const k = `${root}|${sig}`;
    let s = idx.get(k);
    if (!s) { s = new Set(); idx.set(k, s); }
    for (const v of (g.value_seen || [])) s.add(v);
  };
  for (const v of Object.values(schema.variants || {})) {
    const root = mnemonicRoot(v);
    if (!root) continue;
    for (const g of (v.modifier_groups || [])) add(root, g);
    for (const o of (v.operands || [])) {
      if (o.modifier_group) add(root, o.modifier_group);
      for (const eg of (o.extra_modifier_groups || [])) add(root, eg);
    }
  }
  return idx;
}

// Minus this variant's own values, so this / sibling / none never overlap.
function siblingSeenFor(v, g) {
  const idx = state.siblingSeen;
  if (!idx) return new Set();
  const root = mnemonicRoot(v);
  const sig = bitsSignature(g);
  if (!root || !sig) return new Set();
  const all = idx.get(`${root}|${sig}`);
  if (!all) return new Set();
  const own = new Set(g.value_seen || []);
  const out = new Set();
  for (const x of all) if (!own.has(x)) out.add(x);
  return out;
}

function extractFieldsFromState(state_) {
  const seen = new Set();
  const fields = [];
  for (let b = 0; b < IC_BITS; b++) {
    const r = state_.regions[b];
    const key = r.groupKey;
    if (seen.has(key)) continue;
    seen.add(key);
    if (r.kind === 'reserved' || r.kind === 'ctrl' || r.kind === 'opcode') continue;
    const compound = r.meta && Array.isArray(r.meta.compoundBits) && r.meta.compoundBits.length ? r.meta.compoundBits : null;
    const totalLen = compound ? compound.reduce((acc, [, ln]) => acc + ln, 0) : r.fieldLen;
    fields.push({
      start: compound ? compound[0][0] : r.fieldStart,
      len: totalLen,
      label: r.label || r.kind,
      cls: r.kind,
      meta: r.meta || null,
      bitsList: compound,
      groupKey: key,
    });
  }
  return fields.sort((a, b) => a.start - b.start);
}

// Bits of the field's window the painted map gives to a different field: its table is indexed jointly over
// them, and this field's dropdown must never rewrite them.
function fieldSharedBits(field, regions) {
  const wins = field.bitsList || [[field.start, field.len]];
  const out = [];
  let shift = 0;
  for (const [st, ln] of wins) {
    for (let i = 0; i < ln; i++) {
      const r = regions[st + i];
      if (r && field.groupKey && r.groupKey !== field.groupKey && r.kind !== 'reserved' && r.kind !== 'ctrl') {
        out.push({ bit: st + i, shift: shift + i, owner: r.label || r.kind });
      }
    }
    shift += ln;
  }
  return out;
}

// null when there is nothing to slice, [] when no option is consistent.
function contextSliceOptions(opts, shared, ic) {
  if (!opts || !opts.length || !shared || !shared.length) return null;
  const want = shared.map(s => ({
    shift: s.shift,
    bit: Number((ic >> BigInt(s.bit)) & 1n),
  }));
  return opts.filter(o =>
    want.every(w => ((o.value >> w.shift) & 1) === w.bit));
}

// An empty slice disables the dropdown and never falls back to the unsliced table.
function applyContextGate(opts, sharedCtx, ic) {
  if (!opts || !sharedCtx || !sharedCtx.length) { return { opts, ctxGated: false, ctxEmpty: false }; }
  const sliced = contextSliceOptions(opts, sharedCtx, ic);
  if (!sliced) return { opts, ctxGated: false, ctxEmpty: false };
  if (!sliced.length) return { opts: [], ctxGated: true, ctxEmpty: true };
  if (sliced.length < opts.length) { return { opts: sliced, ctxGated: true, ctxEmpty: false }; }
  return { opts, ctxGated: false, ctxEmpty: false };
}

// Segment[0] contributes the LSB.
function windowsToBits(wins) {
  const out = [];
  for (const [st, ln] of wins) { for (let i = 0; i < ln; i++) out.push(st + i); }
  return out;
}

// The map paints one owner per bit, so an overpainted joint table gets no row, yet its effect is real:
// F2FP's src suffix prints .H1/.B2 from bits the head-modifier split pooled as inert.
function overlappingValueTables(v, ownWins) {
  const ownBits = new Set(windowsToBits(ownWins));
  const ownSig = JSON.stringify(ownWins);
  const out = [];
  const consider = (g, label) => {
    if (!g || !g.values || !Object.keys(g.values).length) return;
    const wins = Array.isArray(g.bits) && g.bits.length ? g.bits : Number.isInteger(g.start) ? [[g.start, g.len]] : null;
    if (!wins || JSON.stringify(wins) === ownSig) return;
    if (!windowsToBits(wins).some(b => ownBits.has(b))) return;
    out.push({ label, wins, values: g.values });
  };
  for (const o of (v.operands || [])) {
    if (o.modifier_group) {
      consider(o.modifier_group,
               `${o.modifier_group.role || 'suffix'}·op${o.index}`);
    }
    for (const eg of (o.extra_modifier_groups || [])) { consider(eg, `${eg.role || 'suffix'}·op${o.index}`); }
  }
  for (const g of (v.modifier_groups || [])) { consider(g, g.role || 'modifier'); }
  return out;
}

// A pooled inert group can straddle several render sources.
function intersectOwnWindows(ownWins, jointWins) {
  const jointBits = new Set(windowsToBits(jointWins));
  const out = [];
  for (const b of windowsToBits(ownWins)) { if (jointBits.has(b)) out.push([b, 1]); }
  return out;
}

// null, never a guess, when a bit is not indexed, matching rows disagree, no row matches, or nothing prints.
function projectJointOptions(jointWins, jointValues, ownWins, ic) {
  if (!jointValues) return null;
  const jointBits = windowsToBits(jointWins);
  const ownBits = windowsToBits(ownWins);
  if (ownBits.length > 6 || jointBits.length > 30) return null;
  const ownPos = new Map();
  ownBits.forEach((b, i) => ownPos.set(b, i));
  if (!ownBits.every(b => jointBits.includes(b))) return null;
  const labels = new Map();
  let rows = 0;
  for (const [k, name] of Object.entries(jointValues)) {
    const kv = Number(k);
    if (!Number.isSafeInteger(kv) || typeof name !== 'string') return null;
    let ownVal = 0;
    let ok = true;
    for (let p = 0; p < jointBits.length; p++) {
      const bitSet = (kv >> p) & 1;
      const own = ownPos.get(jointBits[p]);
      if (own !== undefined) {
        ownVal |= bitSet << own;
      } else if (BigInt(bitSet) !== ((ic >> BigInt(jointBits[p])) & 1n)) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    rows++;
    const prev = labels.get(ownVal);
    if (prev !== undefined && prev !== name) return null;
    labels.set(ownVal, name);
  }
  if (!rows) return null;
  const n = 1 << ownBits.length;
  const opts = [];
  let named = 0;
  for (let i = 0; i < n; i++) {
    const name = labels.get(i);
    if (name != null && name !== '') named++;
    opts.push({ value: i,
                label: name ? '.' + name : '(none)',
                seen: 'none',
                reserved: name ? placeholderKind(name) : '' });
  }
  if (!named) return null;
  return { opts, rows };
}

// All-reserved returns [].
function randomizableFieldOptions(opts) {
  if (!opts || !opts.length) return [];
  const legal = opts.filter(o => o.seen !== 'illegal' && !o.reserved);
  const attested = legal.filter(o =>
    o.seen === 'this' || o.seen === 'sibling' || o.seen === undefined);
  return attested.length ? attested : legal;
}

// null for opcode bits; `seen` lets the UI dim legal-but-unseen entries.
function fieldOptions(field) {
  const { meta, len } = field;
  const max = (1 << len) - 1;
  if (!meta) return null;
  if (meta.values) {
    const status = meta.valueStatus || {};
    const seen = new Set(meta.valueSeen || []);
    const sibling = meta.valueSeenSibling instanceof Set ? meta.valueSeenSibling : new Set(meta.valueSeenSibling || []);
    // The union of named and probed indices, not 0..max: a wide compound table's max dwarfs its names.
    const idxs = Object.keys(meta.values).map(Number);
    for (const k of Object.keys(status)) { if (!(k in meta.values)) idxs.push(Number(k)); }
    idxs.sort((a, b) => a - b);
    const opts = [];
    for (const i of idxs) {
      if (!(i >= 0 && i <= max)) continue;
      const name = meta.values[String(i)];
      // Null entries are indices nvdisasm rejects or that print no token. Illegal ones are listed disabled,
      // unprobed ones dropped; reserved names are tagged for the hide toggle and Random.
      const k = String(i);
      const isIllegal = status[k] === 'illegal';
      if (!isIllegal && name == null) continue;
      const seenWhere = isIllegal ? 'illegal' : seen.has(k) ? 'this' : sibling.has(k) ? 'sibling' : 'none';
      const display = isIllegal ? `(illegal: ${k})` : (name === '' ? '(none)' : '.' + name);
      opts.push({ value: i, label: display, seen: seenWhere,
                  reserved: isIllegal ? '' : placeholderKind(name) });
    }
    // A 1-bit group often names one value; the other is the plain token-less form. Only len===1: wider
    // fields would fabricate meaning.
    if (len === 1 && opts.length === 1 && status[String(opts[0].value === 0 ? 1 : 0)] !== 'illegal') {
      const other = opts[0].value === 0 ? 1 : 0;
      opts.push({ value: other, label: '(empty)', seen: 'none', reserved: '' });
      opts.sort((a, b) => a.value - b.value);
    }
    return opts;
  }
  if (meta.flag) {
    const fs = meta.flagStatus;
    const compat = meta.flagCompat ||
      (meta.variantKey != null ? flagCompatFor(meta.variantKey, meta.flagBit) : null);
    const seen = new Set(meta.flagSeen || []);
    const opts = [];
    const seenWhere = (k, illegal) => illegal ? 'illegal' : seen.has(k) ? 'this' : 'none';
    const offIllegal = fs === 'illegal_when_clear';
    const onIllegal = fs === 'illegal_when_set';
    opts.push({ value: 0,
      label: offIllegal ? '(illegal off)' :
        compat?.status === 'opcode-routing' || compat?.status === 'unmodeled-structural' ? '(selector off)' : '(off)',
      seen: seenWhere('0', offIllegal) });
    const suffix = fs === 'ignored' ? ' (no effect)' : '';
    let onLabel = '.' + meta.flagName + suffix;
    if (compat?.status === 'opcode-routing') {
      onLabel = `routing: ${compat.declared?.root || compat.our?.root || '?'} → ${compat.oracle?.root || '?'}`;
    } else if (compat?.status === 'unmodeled-structural') {
      onLabel = `structural selector: operands ${compat.our?.count ?? '?'} → ${compat.oracle?.count ?? '?'}`;
    } else if (!compat) {
      onLabel += ' (oracle check pending)';
    } else if (compat.status === 'inconclusive') { onLabel += ' (oracle inconclusive)'; }
    opts.push({ value: 1,
      label: onIllegal ? `.${meta.flagName} (illegal)` : onLabel,
      seen: seenWhere('1', onIllegal) });
    return opts;
  }
  if (meta.predicate) {
    const opts = [];
    for (let i = 0; i <= max; i++) {
      let label;
      if (len >= 4) {
        const base = i & 7;
        const inv = i & 0x8;
        const name = base === 7 ? 'PT' : 'P' + base;
        label = (inv ? '!' : '') + name;
      } else { label = i === max ? 'PT' : 'P' + i; }
      opts.push({ value: i, label });
    }
    return opts;
  }
  if (meta.operandKind) {
    const k = meta.operandKind;
    const sentinelName = { R: 'RZ', UR: 'URZ', P: 'PT', UP: 'UPT' }[k];
    if (!sentinelName) return null;
    const opts = [];
    for (let i = 0; i <= max; i++) {
      let label = i === max ? sentinelName : `${k}${i}`;
      const derived = (meta.derivedSentinels || []).filter(x => x.value === i);
      if (derived.length) { label += ` · selects ${derived.flatMap(x => x.tokens).map(t => '.' + t).join('')}`; }
      opts.push({ value: i, label });
    }
    return opts;
  }
  return null;
}

// The back-bar hash must carry view:browse: applyHash's op-only rule keeps the current view.
function bitmapBackHash(op) {
  const parts = [];
  if (state.arch) parts.push('arch:' + encodeURIComponent(state.arch));
  parts.push(encodeURIComponent(op.name));
  if (state.selectedVariant) parts.push('v:' + encodeURIComponent(state.selectedVariant));
  parts.push('view:browse');
  return '#' + parts.join('/');
}

function renderBitmapView() {
  const op = state.opList.find(o => o.name === state.selectedOp);
  const target = document.getElementById('bitmapContainer');
  if (!op) {
    target.innerHTML = `<div class="empty-state"><h2>Bit map</h2><p><a class="bitmap-back-link" href="${buildViewHash('browse')}">← Back to Browse</a> — then pick an opcode to lay every variant's bit map out together.</p></div>`;
    return;
  }
  const backHash = bitmapBackHash(op);
  const inner = document.createElement('div');
  const bar = document.createElement('div');
  bar.className = 'bitmap-topbar';
  bar.innerHTML =
    `<a class="bitmap-back-link" href="${backHash}">← Back to ${escapeHtml(op.name)} (Browse)</a>` +
    `<span class="bitmap-title">Bit map &middot; ${escapeHtml(op.name)} &middot; ${op.variants.length} variant${op.variants.length === 1 ? '' : 's'}</span>`;
  inner.appendChild(bar);
  for (const v of op.variants) {
    const container = document.createElement('div');
    container.className = 'section';
    const sketch = operandLayout(v);
    container.innerHTML = `<h3>${escapeHtml(v.ins_key || v.key)}</h3>` +
      (sketch ? `<div class="sample-line">Operand layout &middot; ${escapeHtml(sketch)}</div>` : '');
    const box = document.createElement('div');
    container.appendChild(box);
    renderBitLayout(box, v);
    inner.appendChild(container);
  }
  target.innerHTML = '';
  target.appendChild(inner);
}

// Destination and source registers for the common case; misses predicate-only writes.
function extractRegs(line) {
  let s = stripSassGuard(line).replace(/\s*\/\/.*$/, '').replace(/;$/, '').trim();
  const head = s.split(/\s+/)[0];
  const opsPart = s.slice(head.length).trim();
  if (!opsPart) return { dst: null, srcs: [] };
  const tokens = [];
  let depth = 0, cur = '';
  for (const ch of opsPart) {
    if (ch === '[' || ch === '(') depth++;
    else if (ch === ']' || ch === ')') depth--;
    if (ch === ',' && depth === 0) { tokens.push(cur.trim()); cur = ''; }
    else cur += ch;
  }
  if (cur.trim()) tokens.push(cur.trim());
  const getRegs = tok => (tok.match(SASS_REG_AND_ZERO_RE) || []).filter(r => r !== 'RZ' && r !== 'URZ' && r !== 'PT' && r !== 'UPT');
  // Loads keep dst first with a bracketed address; stores have no dst register, or PT first.
  const isStore = /^(ST|STG|STL|STS|STT|STSM|STAS|UTMASTG|UTCST)/.test(head);
  const isBarrier = /^(BAR|MEMBAR|FENCE|NOP|EXIT|RET|KILL|BRA|BRX|BSSY|BSYNC|DEPBAR|WARPSYNC|YIELD)/.test(head);
  let dst = null;
  let srcs = [];
  if (isBarrier || isStore) {
    for (const t of tokens) srcs.push(...getRegs(t));
  } else {
    const firstRegs = getRegs(tokens[0] || '');
    if (firstRegs.length) dst = firstRegs[0];
    for (const t of tokens.slice(1)) srcs.push(...getRegs(t));
    // A leading predicate followed by another predicate or register: both are destinations.
    if (dst && SASS_PRED_TEST_RE.test(dst) && tokens.length > 1) {
      const second = getRegs(tokens[1])[0];
      if (second && SASS_REAL_REG_TEST_RE.test(second)) {
        srcs = [];
        for (const t of tokens.slice(2)) srcs.push(...getRegs(t));
        return { dst, dst2: second, srcs };
      }
    }
  }
  return { dst, dst2: null, srcs };
}

const decodeChunkAuto = chunk => decodeHexChunk(chunk, postJson, archBody());
// Render one decoded instruction like the LAYOUT card: decode line, ctrl block, lo/hi hex.
function renderDecodedInstruction(idx, info, loHex, hiHex, usedLabel) {
  const esc = escapeHtml;
  // Emitted only when artifacts are loaded, so the decoder stays byte-identical without them.
  const attRow = attestAvailable()
    ? `<div class="hd-att" data-att-idx="${idx}" hidden><span class="hd-att-lbl">corpus:</span><span class="decoded-value"></span></div>`
    : '';
  const orderTag = usedLabel
    ? `<span class="hd-order-tag" title="Byte order: from the paste format when it implies one (0x literals or bare 32-hex words, decoded fail-closed), else auto-picked by best schema-match score">${esc(usedLabel)}</span>`
    : '';
  const schemaLine = info.schemaDecode ? `<div class="hd-schema">${esc(info.schemaDecode)}` +
      `<button class="sass-search-btn hd-sass-search" data-sass="${esc(info.schemaDecode)}" ` +
      `title="Search the cubin corpus for this instruction (Corpus-search tab)">⌕</button></div>`
    : `<div class="hd-schema hd-schema-miss">— no schema match —</div>`;
  // A bare "ctrl:" row read as a bug.
  const ctrlLine = info.ctrl ? `<div class="hd-ctrl">ctrl: <code>${esc(info.ctrl)}</code></div>`
    : '<div class="hd-ctrl hd-ctrl-none">ctrl: not carried by this input</div>';
  const opLink = info.opName && state.opList.find(o => o.name === info.opName)
    ? `<a class="hd-oplink" href="${buildOpHash(info.opName)}">${esc(info.opName)}</a>`
    : esc(info.opName || '?');
  const insKeyCell = info.insKey ? esc(info.insKey) : '—';
  const altMatchesHtml = info.altMatches.length
    ? `<div class="hd-alts" title="Lower-scoring variant candidates, with their scores">alt: ${info.altMatches.map(m => `<span class="hd-alt">${esc(m.ins_key || m.vk)} (${m.score.toFixed(0)})</span>`).join(' ')}</div>`
    : '';
  return `<div class="hd-ins">
    <div class="hd-ins-head">
      <span class="hd-idx">#${idx + 1}</span>
      <span class="hd-opname">${opLink}</span>
      <span class="hd-inskey">${insKeyCell}</span>
      ${orderTag}
    </div>
    ${schemaLine}
    ${ctrlLine}
    <div class="hd-hex">
      <span class="hd-hex-lbl">lo</span><code class="hd-hex-val copyable" data-copy="0x${loHex}">0x${loHex}</code>
      <span class="hd-hex-lbl">hi</span><code class="hd-hex-val copyable" data-copy="0x${hiHex}">0x${hiHex}</code>
    </div>
    ${altMatchesHtml}
    ${attRow}
  </div>`;
}

function clearHexResult() {
  lifecycle.advance('hexRun');
  const out = document.getElementById('disResult');
  if (out) out.innerHTML = '';
}

async function runHexDecoder() {
  const inp = document.getElementById('disInput');
  const out = document.getElementById('disResult');
  if (!inp || !out) return;
  const seq = lifecycle.advance('hexRun'), arch = state.arch, archSeq = lifecycle.version('archSwitch');
  const text = inp.value;
  const current = () => seq === lifecycle.version('hexRun') && archSeq === lifecycle.version('archSwitch') &&
    arch === state.arch && text === inp.value;
  const parsed = parseHexBlob(text);
  if (!parsed.ok) {
    const hint = parsed.stripped != null
      ? `<div class="hd-err-hint">stripped input: ${parsed.stripped.length} hex digit${parsed.stripped.length === 1 ? '' : 's'} (need a multiple of 32 for whole instructions)</div>`
      : '';
    out.innerHTML = `<div class="hd-err">Could not parse hex: ${escapeHtml(parsed.error)}</div>${hint}`;
    return;
  }
  const { icList } = parsed;
  out.innerHTML = '<div class="asm-pending">decoding…</div>';
  let decoded;
  try {
    decoded = await Promise.all(icList.map(async item => {
      const { info, usedLabel, loHex, hiHex } = await decodeChunkAuto(item);
  if (!lifecycle.alive) return;
      return { ...item, info, usedLabel, loHex, hiHex };
    }));
  if (!lifecycle.alive) return;
  } catch (e) {
  if (!lifecycle.alive) return;
    if (!current()) return;
    out.innerHTML = `<div class="hd-err">decode request failed: ${escapeHtml(e.message || String(e))}</div>`;
    return;
  }
  if (!current()) return;
  const total = decoded.length;
  const matched = decoded.filter(d => d.info.schemaDecode).length;
  const byOrder = {};
  for (const d of decoded) byOrder[d.usedLabel] = (byOrder[d.usedLabel] || 0) + 1;
  const orderChips = Object.entries(byOrder).sort((a, b) => b[1] - a[1])
    .map(([label, n]) => `<span class="hd-order-chip" title="Byte order: from the paste format when it implies one, else auto-picked by best schema-match score">${escapeHtml(label)} × ${n}</span>`)
    .join(' ');
  const summary = `<div class="hd-summary">
    <span class="hd-sum-stat">${escapeHtml(displayArch(arch))}</span>
    <span class="hd-sum-stat"><b>${total}</b> instruction${total === 1 ? '' : 's'}</span>
    <span class="hd-sum-stat">${matched}/${total} schema-matched</span>
    <span class="hd-sum-orders">${orderChips}</span>
  </div>`;
  const rows = decoded.map((d, i) => renderDecodedInstruction(i, d.info, d.loHex, d.hiHex, d.usedLabel)).join('');
  const warnBanner = parsed.warning ? `<div class="hd-warn">⚠ ${escapeHtml(parsed.warning)}</div>` : '';
  out.innerHTML = warnBanner + summary + `<div class="hd-list">${rows}</div>`;
  out.querySelectorAll('.copyable').forEach(el => {
    lifecycle.listen(el, 'click', () => copyWithFlash(el, el.dataset.copy || el.textContent));
  });
  // One /api/attest per distinct encoding; a newer seq or a degraded payload leaves the row hidden.
  if (attestAvailable()) {
    out.querySelectorAll('.hd-att[data-att-idx]').forEach(row => {
      const item = decoded[+row.dataset.attIdx];
      if (!item || !item.info.schemaDecode) return;
      // loHex/hiHex are rewritten to the winner, so hi||lo is its ic-order hex.
      ensureAttestHex(item.hiHex + item.loHex, 'ic').then(lifecycle.guard(d => {
        if (!current()) return;
        renderAttestDecodeRow(row, d);
      }));
    });
  }
  // A bare word that missed as big-endian: if its lo||hi reading routes, say how to paste it.
  if (String(parsed.strategy || '').startsWith('raw')) {
    const cards = out.querySelectorAll('.hd-ins');
    decoded.forEach((d, i) => {
      if (d.info.schemaDecode || d.impliedOrder !== 'be' || !cards[i]) return;
      postJson('/api/decode', { hex: d.fullHex, order: 'nsight', ...archBody() }).then(lifecycle.guard(r => {
        const hint = r && r.ok && r.matched ? hexPairHint(d.fullHex, r.sass) : '';
        if (!hint || !current()) return;
        const div = document.createElement('div');
        div.className = 'hd-pair-hint';
        div.textContent = hint;
        cards[i].appendChild(div);
      })).catch(lifecycle.guard(() => {}));
    });
  }
}

// Best-effort; never throws.
function loadIcIntoBitEditor(vk, icHex) {
  if (!vk || !icHex) return false;
  vk = state.synthAlias?.get(vk) || vk;
  // Find the opList entry that owns a variant with this exact key.
  let opName = null;
  for (const op of state.opList) { if (op.variants.some(v => v.key === vk)) { opName = op.name; break; } }
  if (!opName) return false;
  state.labOverride = opName;
  if (opLinkTarget(state.view) === 'drawer') openOpDrawer();
  else switchView('browse');
  if (state.fp64Filter || state.selectedCategories.size) {
    state.fp64Filter = false;
    state.selectedCategories.clear();
  }
  selectOp(opName);
  state.selectedVariant = vk;
  renderDetail();
  const box = document.getElementById('detailBitlayout');
  if (box && box._setIc) {
    const hex = icHex.startsWith('0x') ? icHex : '0x' + icHex;
    box._setIc(hex);
    box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    document.querySelector(`.opcode-item[data-op="${opName}"]`)
      ?.scrollIntoView({ block: 'center' });
    return true;
  }
  return false;
}

function bindHexDecoder() {
  const btn = document.getElementById('disBtn');
  const inp = document.getElementById('disInput');
  const clearBtn = document.getElementById('disClearBtn');
  const shareBtn = document.getElementById('disShareBtn');
  if (btn) lifecycle.listen(btn, 'click', runHexDecoder);
  if (clearBtn && inp) {
    lifecycle.listen(clearBtn, 'click', () => {
      inp.value = '';
      lsRemove('sass_isa.disInput');
      clearHexResult();
    });
  }
  if (shareBtn && inp) {
    lifecycle.listen(shareBtn, 'click', () => {
      const raw = inp.value;
      if (!raw.trim()) {
        shareBtn.textContent = 'Nothing to share';
        lifecycle.timeout(() => { shareBtn.textContent = 'Copy share link'; }, 1200);
        return;
      }
      const b64 = btoa(unescape(encodeURIComponent(raw)))
        .replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
      const url = `${location.origin}${location.pathname}#arch:${encodeURIComponent(state.arch)}/view:disasm/hex:${b64}`;
      navigator.clipboard?.writeText(url).then(lifecycle.guard(() => {
        shareBtn.textContent = 'Copied!';
        lifecycle.timeout(() => { shareBtn.textContent = 'Copy share link'; }, 1200);
      })).catch(lifecycle.guard(() => {
        shareBtn.textContent = 'Copy failed';
        lifecycle.timeout(() => { shareBtn.textContent = 'Copy share link'; }, 1200);
      }));
    });
  }
  if (inp) {
    const saved = lsGet('sass_isa.disInput');
    if (saved && !inp.value) inp.value = saved;
    lifecycle.listen(inp, 'input', () => { clearHexResult(); lsSet('sass_isa.disInput', inp.value); });
    lifecycle.listen(inp, 'keydown', (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        runHexDecoder();
      }
    });
  }
}

export { applyContextGate, bindHexDecoder, bitEditorQuery, buildSiblingSeenIndex, captureDecodeState,
  clearHexResult, currentDecodeText, decodeCaptureHasContent, decodeTimingTitle,
  diffSassHtml, extractFieldsFromState, extractRegs, fieldOptions, fieldSharedBits, intersectOwnWindows,
  loadIcIntoBitEditor, markUnnamedTokensHtml, overlappingValueTables, parseIntFlexible, projectJointOptions,
  pulseField, randomizableFieldOptions, removeCrossSmPanel, renderBitmapView, restoreDecodeState,
  routeMismatchInfo, runHexDecoder, scheduleCrossSm, setFieldHover, showVariantSampleLink,
  showVariantSampleNote, siblingSeenFor, windowsToBits };
