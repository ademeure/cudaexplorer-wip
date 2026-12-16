// Evidence badges: per-arch attestation, suppressed axes, and the F2FP layer model.
import { archCapability, archEntry, escapeHtml, lifecycle, state } from './core.js';
import { fetchJsonOrNull, memoJson } from './nav.js';
import { archQuery, displayArch, shortArch } from './arch.js';
import { fmtCount } from './detail.js';
import { bitEditorQuery } from './decode.js';

// "Attestation" = a real compiler emitted this on this arch (/api/attest*).

// Absent or {available:false} collapses to null and every surface no-ops.
function axisMatrix(payload) { return payload && payload.available ? payload : null; }

function axisSuppressed(payload) { return payload?.suppressed || null; }

// -1 when the matrix is absent or that arch publishes no artifact of its own: evidence is never borrowed
// between SMs. `scanLegacy`: an all-null column in a pre-available_archs matrix published nothing.
function axisArchIndex(m, arch, scanLegacy) {
  if (!m || !Array.isArray(m.archs)) return -1;
  const i = m.archs.indexOf(arch);
  if (i < 0) return -1;
  if (Array.isArray(m.available_archs))
    return m.available_archs.includes(arch) ? i : -1;
  if (!scanLegacy) return i;
  for (const row of Object.values(m.variants || {}))
    if (row && row[i] != null) return i;
  return -1;
}

function attestAvailable() { return !!state.attestMatrix; }

// Artifacts the server withheld as stale, [{what, reason}]; distinct from "no artifact exists".
function evidenceSuppressed(arch = state.arch) {
  if (state.publicInstall) return [];
  const sup = archEntry(arch)?.suppressed || {};
  const out = [];
  if (sup.coverage) out.push({ what: 'evidence', reason: sup.coverage });
  const att = sup.attestation || state.attestSuppressed?.[arch];
  if (att) out.push({ what: 'attestation', reason: att });
  return out;
}

function evidenceSuppressedPillsHtml(arch = state.arch) {
  return evidenceSuppressed(arch).map(s => {
    const brief = String(s.reason).split(';')[0].trim();
    const tip = `${s.what} suppressed: ${s.reason}. The on-disk artifact is stale (built against different inputs than the live schema), so the server withholds it rather than show wrong evidence. This is not "no data": rebuild the artifact to restore the ${s.what} column.`;
    return `<span class="mx-stale-warn" style="display:inline-block;margin-left:8px;padding:0 6px;border:1px solid #b45309;border-radius:8px;color:#b45309;font-size:11px;white-space:nowrap;vertical-align:middle" title="${escapeHtml(tip)}">⚠ ${escapeHtml(s.what)} suppressed: ${escapeHtml(brief)}</span>`;
  }).join('');
}

const _attestVkCache = new Map();
function ensureAttestVk(vk) {
  if (!attestAvailable() || !vk) return Promise.resolve(null);
  return memoJson(_attestVkCache, vk,
    '/api/attest?vk=' + encodeURIComponent(vk),
    d => d && d.ok && d.available, 'low');
}

// Cached by 32-hex chunk + arch, so a pasted blob fires one fetch per distinct encoding.
const _attestHexCache = new Map();
function ensureAttestHex(hex, order) {
  if (!attestAvailable() || !hex) return Promise.resolve(null);
  const ord = order ? '&order=' + order : '';
  const suffix = archQuery();
  return memoJson(_attestHexCache, hex + ord + suffix,
    '/api/attest?hex=' + hex + ord + suffix,
    d => d && d.ok, 'low');
}

// A null slot means that arch has no artifact: unknown, not zero.
function attestMatrixRow(vk) {
  const m = state.attestMatrix;
  return m ? (m.variants[vk] || null) : null;
}

// The one axis that still meets legacy matrices.
function attestArchIndex(arch) { return axisArchIndex(state.attestMatrix, arch, true); }

// A null slot is unknown, never real.
function variantAttestPass(mode, row, archIdx) {
  if (mode === 'any') return Array.isArray(row) && row.some(n => n > 0);
  if (mode === 'this')
    return Array.isArray(row) && archIdx >= 0 && Number(row[archIdx]) > 0;
  return true;
}

// <arch> = emitted on the browsed arch; other SMs = emitted only elsewhere; oracle-only = accepted by
// nvdisasm, absent from the historical sample; dash = no artifact. Sorts in that order.
function attestCell(vk) {
  const row = attestMatrixRow(vk);
  const none = { html: '<td class="mx-att-cell"><span class="mx-att none" title="No corpus-attestation artifact covers this variant: whether a real compiler emits it is unknown.">—</span></td>', sort: -1 };
  if (!row) return none;
  const archs = state.attestMatrix.archs;
  const browsed = state.arch;
  const present = [], hitArchs = [];
  let thisRows = 0, totalRows = 0;
  archs.forEach((a, i) => {
    const n = row[i];
    if (n == null) return;
    present.push(a);
    if (n > 0) { totalRows += n; hitArchs.push(a); if (a === browsed) thisRows = n; }
  });
  if (!present.length) return none;
  const others = hitArchs.filter(a => a !== browsed);
  if (thisRows > 0) {
    const tip = `The historical sample contains ${thisRows.toLocaleString()} observations of this variant on ${displayArch(browsed)}.`
      + (others.length ? ` It also appears on ${others.map(displayArch).join(', ')}.` : '');
    return { html: `<td class="mx-att-cell"><span class="mx-att this-sm" title="${escapeHtml(tip)}">${escapeHtml(browsed)} ✓${others.length ? ` +${others.length}` : ''}</span></td>`,
             sort: 3e12 + totalRows };
  }
  if (others.length) {
    const tip = `Historical compiler output includes this variant on ${others.map(displayArch).join(', ')}. It was absent from the sample for ${displayArch(browsed)}.`;
    return { html: `<td class="mx-att-cell"><span class="mx-att other-sm" title="${escapeHtml(tip)}">other SM${others.length === 1 ? '' : 's'} (${others.length})</span></td>`,
             sort: 2e12 + totalRows };
  }
  const tip = `Accepted by nvdisasm and absent from the historical sample (${present.map(displayArch).join(', ')}).`;
  return { html: `<td class="mx-att-cell"><span class="mx-att oracle" title="${escapeHtml(tip)}">oracle-only</span></td>`,
           sort: 0 };
}

// Tokens are the arch-stable join key (bit positions differ), so this merges across per_arch.
function attestTokenReal(payload) {
  const map = new Map();
  if (!payload) return map;
  for (const [arch, e] of Object.entries(payload.per_arch || {})) {
    for (const g of (e.groups || [])) {
      for (const [tok, n] of Object.entries(g.tokens || {})) {
        if (!(n > 0)) continue;
        let m = map.get(tok);
        if (!m) map.set(tok, m = {});
        m[arch] = (m[arch] || 0) + n;
      }
    }
  }
  return map;
}

// Shared by the verdict pill and the modifier decoration, so lazy group re-renders can re-decorate.
let _attestModReal = null;    // token -> {arch: rows} for the OPEN variant
let _attestModVk = null;      // the vk _attestModReal belongs to

function updateAttestForVariant(vk) {
  _attestModReal = null;
  _attestModVk = vk;
  if (!attestAvailable()) return;
  ensureAttestVk(vk).then(lifecycle.guard(d => {
    if (_attestModVk !== vk) return;
    _attestModReal = attestTokenReal(d);
    const pill = document.getElementById('attVerdictPill');
    if (pill && pill.dataset.vk === vk && d) {
      pill.innerHTML = attestVerdictHtml(d);
      pill.hidden = false;
    }
    decorateAttestModifiers(d);
  }));
}

function attestVerdictHtml(d) {
  const browsed = state.arch;
  const pa = d.per_arch || {};
  const be = pa[browsed];
  const thisRows = be && be.in_schema ? Number(be.rows) : 0;
  const otherHit = Object.entries(pa).some(([a, e]) =>
    a !== browsed && e && e.available !== false && e.in_schema && Number(e.rows) > 0);
  let v, label, tip;
  if (Number.isFinite(thisRows) && thisRows > 0) {
    v = 'this-sm'; label = 'attested · this SM';
    tip = `Historical compiler output includes this variant on ${displayArch(browsed)}, the SM you're browsing.`;
  } else if (otherHit) {
    v = 'other-sm'; label = 'attested · other SMs';
    tip = `The historical sample contains no examples on ${displayArch(browsed)}. The badges identify the SMs with evidence.`;
  } else if (d.summary && d.summary.verdict === 'not-in-schema') {
    v = 'not-in-schema'; label = 'no data';
    tip = 'This variant appears in no corpus-attestation artifact.';
  } else {
    v = 'oracle-only'; label = 'oracle-only';
    tip = 'nvdisasm accepts this variant. The historical sample contains no examples of it.';
  }
  const chips = Object.entries(pa).map(([a, e]) => {
    if (!e || e.available === false) return '';
    const arch = escapeHtml(a);
    const label = escapeHtml(shortArch(a));
    const bcls = a === browsed ? ' browsed' : '';
    const bnote = a === browsed ? " — the SM you're browsing" : '';
    const rows = Number(e.rows);
    if (!e.in_schema) return `<span class="att-chip na${bcls}" title="${arch}: not in this arch's schema${bnote}">${label} n/a</span>`;
    if (Number.isFinite(rows) && rows > 0) return `<span class="att-chip real${bcls}" title="${arch}: ${rows.toLocaleString()} historical compiler observations${bnote}${e.matched_by === 'ins_key' ? ' (ins_key sibling match)' : ''}">${label} ${fmtCount(rows)}</span>`;
    return `<span class="att-chip oracle${bcls}" title="${arch}: in the schema, absent from the historical sample${bnote}">${label} 0</span>`;
  }).filter(Boolean).join('');
  if (chips) return '<span class="att-history">Historical counts by SM</span>' + chips;
  return `<span class="att-verdict ${v}" title="${escapeHtml(tip)}">${label}</span>`;
}

// Idempotent.
function decorateAttestModifiers(d) {
  const host = document.getElementById('detailInner');
  if (!host || !_attestModReal) return;
  const oracleOnly = d && d.summary && d.summary.verdict === 'oracle-only';
  host.querySelectorAll('.mn[data-token]').forEach(cell => {
    if (cell.dataset.attDone) return;
    cell.dataset.attDone = '1';
    const m = _attestModReal.get(cell.dataset.token);
    if (!m) return;
    const tip = 'Real-compiler rows: ' +
      Object.entries(m).map(([a, n]) => `${a}: ${n.toLocaleString()}`).join(' · ');
    const dot = document.createElement('span');
    dot.className = 'mv-real-dot';
    dot.title = tip;
    dot.textContent = '●';
    cell.prepend(dot);
    cell.classList.add('mn-real');
  });
  if (oracleOnly) {
    host.querySelectorAll('.mg-card .mg-head').forEach(head => {
      if (head.querySelector('.att-group-oracle')) return;
      const b = document.createElement('span');
      b.className = 'mg-badge att-group-oracle';
      b.title = 'The historical sample contains no modifier combination for this variant.';
      b.textContent = 'oracle-only';
      head.appendChild(b);
    });
  }
}

// The routed variant's roll-up, then this combination's per-arch verdict.
function renderAttestDecodeRow(row, d) {
  if (!row) return;
  if (!d || !d.ok || d.available === false || d.matched === false || !d.summary) {
    row.hidden = true;
    return;
  }
  const val = row.querySelector('.decoded-value');
  if (!val) { row.hidden = true; return; }
  const browsed = state.arch;
  const pa = d.per_arch || {};
  const be = pa[browsed];
  const thisRows = be && be.in_schema ? Number(be.rows) : 0;
  const otherHit = Object.entries(pa).some(([a, e]) =>
    a !== browsed && e && e.available !== false && e.in_schema && Number(e.rows) > 0);
  let vVerd, vLabel, vTip;
  if (Number.isFinite(thisRows) && thisRows > 0) {
    vVerd = 'this-sm'; vLabel = escapeHtml(shortArch(browsed)) + ' ✓';
    vTip = `The routed variant is attested on ${displayArch(browsed)}, the SM you're browsing.`;
  } else if (otherHit) {
    vVerd = 'other-sm'; vLabel = 'other SMs';
    vTip = `The routed variant is attested only on other SMs, not ${displayArch(browsed)}.`;
  } else if (d.summary.verdict === 'not-in-schema') {
    vVerd = 'not-in-schema'; vLabel = 'no data';
    vTip = 'The routed variant is in no corpus-attestation artifact.';
  } else {
    vVerd = 'oracle-only'; vLabel = 'oracle-only';
    vTip = 'nvdisasm accepts this variant. It was absent from the historical sample.';
  }
  let html = `<span class="att-chip variant ${vVerd}" title="${escapeHtml(vTip)} (routed variant ${escapeHtml(d.vk || '')})">variant: ${vLabel}</span>`;
  if (d.combo_per_arch) {
    const chips = Object.entries(d.combo_per_arch).map(([a, e]) => {
      if (!e || e.available === false) return '';
      const arch = escapeHtml(a), rows = Number(e.rows);
      const label = escapeHtml(shortArch(a));
      const bcls = a === browsed ? ' browsed' : '';
      const bnote = a === browsed ? " — the SM you're browsing" : '';
      if (e.verdict === 'not-in-schema') return `<span class="att-chip na${bcls}" title="${arch}: not in this arch's schema${bnote}">${label} n/a</span>`;
      const real = Number.isFinite(rows) && rows > 0;
      return `<span class="att-chip ${real ? 'real' : 'oracle'}${bcls}" title="${arch}: this exact combo ${real ? rows.toLocaleString() + ' historical compiler observations' : 'absent from the historical sample'}${bnote}">${label} ${real ? fmtCount(rows) : '0'}</span>`;
    }).filter(Boolean).join('');
    const combo = d.head_combo ? '.' + escapeHtml(d.head_combo) : '(bare)';
    html += `<span class="att-combo-sep" title="rows for this exact modifier combination">combo ${combo}:</span>${chips}`;
  }
  val.innerHTML = html;
  row.hidden = false;
}

// Big datalist fields are a separate surface.
function decorateFieldOptionsReal(container, d) {
  const real = attestTokenReal(d);
  if (!real.size) return;
  container.querySelectorAll('.field-select option').forEach(o => {
    const lbl = (o.textContent || '');
    if (lbl[0] !== '.') return;
    const m = real.get(lbl.slice(1));
    if (!m) return;
    o.classList.add('opt-real');
    o.title = 'Real-compiler rows: ' +
      Object.entries(m).map(([a, n]) => `${a}: ${n.toLocaleString()}`).join(' · ');
  });
}

// F2FP three-layer model (tools/f2fp/layers.py): Layer 0 an exhaustive oracle map, Layer 1 factored axes,
// Layer 2 the merged compound alias. Arches without layer artifacts lose every surface below.

// tests/_extract_app_fn.mjs matches a const up to the first ';', so these strings hold none.
const F2FP_CLASS_TIP = {
  ILLEGAL: 'ILLEGAL — nvdisasm refuses the encoding, or the combination is ' + 'absent from the exhaustive Layer 0 map. A hard error.',
  COUPLED: 'COUPLED — legal, but these axes share determining bits and are '
    + 'NOT independently settable. The partner axes are named below.',
  ALIAS: 'ALIAS — several distinct encodings render this identical text. The ' + 'canonical writer is the lowest window value.',
  ELIDED: 'ELIDED — this slot’s default renders no token at all, so the ' + 'alias does not show it.',
};

function f2fpAvailable(arch) { return archCapability('f2fp_layers', arch || state.arch); }

const _f2fpCache = new Map();
function ensureF2fp(vk, hex, text) {
  if (!f2fpAvailable()) return Promise.resolve(null);
  const parts = [];
  if (state.arch) parts.push('arch=' + encodeURIComponent(state.arch));
  if (vk) parts.push('vk=' + encodeURIComponent(vk));
  if (hex) parts.push('hex=' + encodeURIComponent(hex));
  if (text) parts.push('text=' + encodeURIComponent(text));
  const url = '/api/f2fp' + (parts.length ? '?' + parts.join('&') : '');
  const key = (state.arch || '') + '|' + (vk || '') + '|' + (hex || '') + '|' + (text || '');
  // Error replies are never memoized: the next visit asks again.
  return memoJson(_f2fpCache, key, url, d => !!d && typeof d === 'object', 'low').then(lifecycle.guard(d => {
    if (!d || !d.ok) _f2fpCache.delete(key);
    return d;
  }));
}

// /api/f2fp `alias` has two shapes: an encoding explanation carries the Layer 2 alias string, a variant
// profile the alias census object. Read it only through these helpers: treating the census as text threw.
function f2fpAliasText(ex) {
  return ex && typeof ex.alias === 'string' && ex.alias ? ex.alias : null;
}
function f2fpAliasCensus(ex) {
  if (!ex) return {};
  if (ex.alias_census && typeof ex.alias_census === 'object') return ex.alias_census;
  return ex.alias && typeof ex.alias === 'object' ? ex.alias : {};
}
// Starting empty would grey out every option.
function f2fpSeedTokens(ex) {
  if (!ex || !ex.mnemonic) return [];
  const first = Array.isArray(ex.alias_preview) ? ex.alias_preview[0] : null;
  const seed = f2fpAliasText(ex) || (first && typeof first.t === 'string' ? first.t : null);
  const head = ex.mnemonic + '.';
  return seed && seed.startsWith(head) ? seed.slice(head.length).split('.') : [];
}

function f2fpDecodeSummary(ex) {
  if (!ex || !ex.available) return null;
  const aliasText = f2fpAliasText(ex);
  if (!aliasText) return null;
  const classes = ex.classes || [];
  const chips = [];
  if (classes.indexOf('ILLEGAL') >= 0) { chips.push({ cls: 'f2fp-illegal', label: 'ILLEGAL', tip: F2FP_CLASS_TIP.ILLEGAL }); }
  if (classes.indexOf('ALIAS') >= 0) {
    chips.push({
      cls: 'f2fp-alias',
      label: 'ALIAS ×' + ex.encodings,
      tip: F2FP_CLASS_TIP.ALIAS + '\n\nCanonical window value: ' + ex.canonical_window_value,
    });
  }
  const coupled = (ex.axes || []).filter(a => a.coupled_with && a.coupled_with.length && !a.elided);
  if (coupled.length) {
    chips.push({
      cls: 'f2fp-coupled',
      label: 'COUPLED',
      tip: F2FP_CLASS_TIP.COUPLED + '\n\n' + coupled.map(a => a.name + '=' + a.token + ' shares bits with '
          + a.coupled_with.map(p => p.axis).join(', ')).join('\n'),
    });
  }
  const elided = (ex.axes || []).filter(a => a.elided);
  if (elided.length) {
    chips.push({
      cls: 'f2fp-elided',
      label: 'ELIDED ×' + elided.length,
      tip: F2FP_CLASS_TIP.ELIDED + '\n\nSlots: ' + elided.map(a => a.name).join(', '),
    });
  }
  let note = '';
  const w = ex.window || {};
  if (w.render_agrees === false) {
    note = 'RENDER DISAGREEMENT — Layer 0 measured ' + w.measured_text;
  } else if (w.status === 'ok') {
    note = 'window ' + w.value + ' · legal in the Layer 0 map';
  } else if (w.status === 'map_omitted') { note = 'alias-level only — this variant’s value map is not indexed'; }
  return {
    alias: aliasText,
    variant: ex.variant,
    matchedBy: ex.matched_by,
    chips: chips,
    note: note,
    disagreement: w.render_agrees === false,
  };
}

function f2fpAxisNote(axis) {
  const bits = [];
  if (axis.elided) bits.push('ELIDED');
  if (axis.coupled_with && axis.coupled_with.length) {
    bits.push('COUPLED with ' + axis.coupled_with.map(p => p.axis + ' (' + p.shared_bits.length + 'b)') .join(', '));
  }
  return bits.join(' · ');
}

function f2fpFmtBits(bits) {
  if (!bits || !bits.length) return '—';
  const runs = [];
  let start = bits[0];
  let prev = bits[0];
  for (let i = 1; i < bits.length; i++) {
    if (bits[i] === prev + 1) { prev = bits[i]; continue; }
    runs.push([start, prev]);
    start = bits[i];
    prev = bits[i];
  }
  runs.push([start, prev]);
  return runs.map(r => (r[0] === r[1] ? String(r[0]) : r[0] + '-' + r[1])) .join(',');
}

// "Matched by opcode" is weaker than an exact variant-key match.
function f2fpMatchNote(ex) {
  if (!ex || !ex.matched_by) return '';
  if (ex.matched_by === 'variant_key') { return 'matched by variant key — the layer artifact names this exact variant'; }
  const why = 'the layer artifact was measured against a different schema '
    + 'generation, so the join is on the opcode (an ISA property) rather than ' + 'the variant key (schema-local)';
  if (ex.matched_by === 'opcode') { return 'matched by opcode ' + ex.opcode + ' — ' + why; }
  if (ex.matched_by === 'opcode+encoding') {
    return 'matched by opcode ' + ex.opcode + ' and these exact bits — ' + why
      + '. Several records share the opcode and the encoding chose between them';
  }
  if (ex.matched_by === 'opcode+alias') {
    return 'matched by opcode ' + ex.opcode + ' and the measured alias — ' + why
      + '. Several records share the opcode and only one measured this alias';
  }
  if (ex.matched_by === 'opcode_ambiguous') {
    return 'opcode ' + ex.opcode + ' has SEVERAL layer measurements and nothing '
      + 'here distinguishes them — showing the first by name, the others are ' + 'listed. Treat this as indicative rather than settled';
  }
  return String(ex.matched_by);
}

function f2fpSiblingNote(ex) {
  if (!ex || !ex.also_measured || !ex.also_measured.length) return '';
  const lead = ex.ambiguous ? 'AMBIGUOUS — nothing in this view distinguishes them, showing '
    : 'also measured at this opcode, not used here: ';
  const rest = ex.ambiguous ? ex.variant + '. Other measurements: ' + ex.also_measured.join(', ') : ex.also_measured.join(', ');
  return lead + rest;
}

function f2fpChipsHtml(chips) {
  return chips.map(c => '<span class="f2fp-chip ' + c.cls + '" title="'
    + escapeHtml(c.tip) + '">' + escapeHtml(c.label) + '</span>').join('');
}

// A predicate, not a sequence number: `ed.seq` is per-instance inside renderBitLayout.
function paintF2fpDecodeRow(container, vk, hex, text, stillCurrent) {
  const row = bitEditorQuery(container, '#decodedF2fp');
  if (!row) return;
  if (!f2fpAvailable() || !vk) { row.hidden = true; return; }
  const paintError = (what, err) => {
    if (stillCurrent && !stillCurrent()) return;
    const html = f2fpFailHtml(what, err);
    const cur = bitEditorQuery(container, '#decodedF2fp');
    const val = cur && cur.querySelector('.decoded-value');
    if (!val) return;
    val.innerHTML = html;
    cur.hidden = false;
  };
  ensureF2fp(vk, hex, text).then(lifecycle.guard(ex => {
    if (stillCurrent && !stillCurrent()) return;
    const cur = bitEditorQuery(container, '#decodedF2fp');
    if (!cur) return;
    // This arch advertises layer data: a missing or ok:false reply is a failure, not absence.
    if (!ex || ex.ok === false) {
      paintError('the layer request failed', (ex && ex.error) || 'no usable reply from /api/f2fp');
      return;
    }
    const s = f2fpDecodeSummary(ex);
    if (!s) { cur.hidden = true; return; }
    const val = cur.querySelector('.decoded-value');
    if (!val) { cur.hidden = true; return; }
    val.innerHTML = '<code class="f2fp-alias-text' + (s.disagreement ? ' f2fp-bad' : '') + '" title="'
      + escapeHtml('Layer 2 compound alias — the merged, ' + (state.publicInstall ? 'searchable ' : 'regex-searchable ')
        + 'field that is an ALIAS of the Layer 1 axes.\n\n' + f2fpMatchNote(ex))
      + '">' + escapeHtml(s.alias) + '</code>' + f2fpChipsHtml(s.chips)
      + (s.note ? '<span class="f2fp-inline-note">' + escapeHtml(s.note) + '</span>' : '');
    cur.hidden = false;
  })).catch(lifecycle.guard(err => paintError('the layer row failed to render', err)));
}

function f2fpSetShown(shown) {
  const sec = document.getElementById('f2fpSection');
  if (sec) sec.hidden = !shown;
  const jump = document.querySelector('[data-detail-jump="#f2fpSection"]');
  if (jump) jump.hidden = !shown;
}

// No measured layer artifact must look exactly as before the feature existed.
function f2fpHide() {
  const box = document.getElementById('f2fpBox');
  if (box) { box.hidden = true; box.innerHTML = ''; }
  f2fpSetShown(false);
}

// A failure is not absence: a TypeError in init once hid the panel unnoticed. So every failure is logged
// and shown inline, through this one helper.
function f2fpFailHtml(what, err) {
  console.error('F2FP layer model: ' + what, err);
  const msg = err && err.message ? err.message : String(err);
  return '<div class="f2fp-res-err f2fp-err" role="alert">✗ ' + escapeHtml(what) + ': ' + escapeHtml(msg) + '</div>';
}
function f2fpShowError(what, err) {
  const html = f2fpFailHtml(what, err);
  const box = document.getElementById('f2fpBox');
  if (!box) return;
  box.innerHTML = html;
  box.hidden = false;
  f2fpSetShown(true);
}

// Arch and variant: an arch switch can keep the same key.
let _f2fpWant = null;
function updateF2fpForVariant(vk) {
  const want = (state.arch || '') + '|' + vk;
  _f2fpWant = want;
  const box = document.getElementById('f2fpBox');
  if (!box) return;
  if (!f2fpAvailable()) { f2fpHide(); return; }
  ensureF2fp(vk, null, null).then(lifecycle.guard(ex => {
    if (_f2fpWant !== want) return;
    const cur = document.getElementById('f2fpBox');
    if (!cur) return;
    if (!ex || ex.ok === false) {
      f2fpShowError('the layer request failed', (ex && ex.error) || 'no usable reply from /api/f2fp');
      return;
    }
    if (!ex.available) { f2fpHide(); return; }
    cur.innerHTML = f2fpPanelHtml(ex);
    cur.hidden = false;
    f2fpSetShown(true);
    initF2fpSearch(cur, ex);
    initF2fpCombo(cur, ex);
  })).catch(lifecycle.guard(err => {
    if (_f2fpWant === want) f2fpShowError('the panel failed to render', err);
  }));
}

function f2fpPanelHtml(ex) {
  const c = ex.counts || {};
  const axes = ex.axes || [];
  const rows = axes.map(a => {
    const tokenCell = a.token != null ? '<code class="f2fp-tok">' + escapeHtml(a.token) + '</code>'
      : (a.elided ? '<span class="f2fp-elided-cell">— elided</span>' : '');
    const vocab = (a.vocabulary || []);
    return '<tr' + (a.elided ? ' class="f2fp-row-elided"' : '') + '>'
      + '<td class="f2fp-slot">' + a.slot + '</td>' + '<td>' + tokenCell + '</td>'
      + '<td class="f2fp-vocab"' + (vocab.length > 8 ? ' title="' + escapeHtml(vocab.join(', ')) + '"' : '') + '>' + escapeHtml(vocab.slice(0, 8).join(', '))
      + (vocab.length > 8 ? ' … (' + vocab.length + ')' : '') + '</td>'
      + '<td class="f2fp-bits" title="Absolute bit positions">' + escapeHtml(f2fpFmtBits(a.bits)) + '</td>'
      + '<td class="f2fp-note">' + escapeHtml(f2fpAxisNote(a)) + '</td>' + '</tr>';
  }).join('');

  const summary = f2fpDecodeSummary(ex);
  const head = summary ? '<div class="f2fp-headline"><code class="f2fp-alias-text' + (summary.disagreement ? ' f2fp-bad' : '') + '">'
      + escapeHtml(summary.alias) + '</code>' + f2fpChipsHtml(summary.chips) + '</div>' : '';

  const sib = f2fpSiblingNote(ex);
  const sibHtml = sib ? '<div class="f2fp-sibling' + (ex.ambiguous ? ' f2fp-sibling-warn' : '') + '">' + escapeHtml(sib) + '</div>' : '';
  const prov = ex.provenance || {};
  const alias = f2fpAliasCensus(ex);
  return head + sibHtml + '<div class="f2fp-meta">' + '<span class="f2fp-mchip" title="' + escapeHtml(f2fpMatchNote(ex)) + '">'
    + escapeHtml(ex.variant) + '</span>' + '<span class="f2fp-mchip">' + (c.axes || 0) + ' axes</span>'
    + '<span class="f2fp-mchip" title="Axis pairs whose determining bits '
    + 'overlap, so they are not independently settable">' + (c.coupled_pairs || 0) + ' coupled pairs</span>'
    + '<span class="f2fp-mchip" title="Legal window values out of the fully '
    + 'enumerated domain: exhaustive, never sampled">' + (c.legal || 0).toLocaleString() + ' legal / '
    + (c.domain || 0).toLocaleString() + '</span>' + '<span class="f2fp-mchip">'
    + (c.distinct_aliases || 0).toLocaleString() + ' aliases</span>' + (alias.max_encodings_per_text > 1
      ? '<span class="f2fp-mchip f2fp-alias" title="' + escapeHtml(F2FP_CLASS_TIP.ALIAS)
        + '">up to ' + alias.max_encodings_per_text + ' encodings/text</span>' : '') + '</div>'
    + '<table class="f2fp-axes"><thead><tr>' + '<th title="Layer 1 binds axes to SLOTS, not tokens: axis j is the j-th '
    + 'emitted modifier token. F2FP draws dst and src types from the same ' + 'vocabulary, so no global token order can exist.">slot</th>'
    + '<th>token</th><th>can emit</th><th>determining bits</th><th>notes</th>'
    + '</tr></thead><tbody>' + rows + '</tbody></table>' + '<div class="f2fp-explorer">'
    + '<label class="f2fp-search-label" title="Pick one token per Layer 1 slot. '
    + 'An option is greyed out when the resulting compound alias is absent from '
    + 'the encoding table.">'
    + 'combination explorer</label>' + '<div id="f2fpCombo"></div></div>' + f2fpSearchHtml(ex)
    + '<div class="f2fp-prov">'
    + (prov.map_included ? '' : ' · value map not indexed for this variant') + '</div>';
}

function f2fpSearchHtml(ex) {
  const mnemonic = escapeHtml(ex.mnemonic || 'F2FP');
  const label = state.publicInstall ? 'find plain text in Layer 2 aliases' : 'search Layer 2 aliases';
  const help = state.publicInstall
    ? 'Find plain text anywhere in a Layer 2 alias for this opcode family on this SM.'
    : 'Regular expression over the Layer 2 compound alias, the merged field that aliases the '
      + 'orthogonal axes. Scoped to this opcode family on this SM.';
  const prefix = ex.axes?.[0]?.vocabulary?.includes('E4M3') ? mnemonic + '.E4M3' : mnemonic;
  const example = state.publicInstall
    ? 'plain text, e.g. ' + prefix
    : 'regex, e.g. ^' + mnemonic + '\\.E4M3.*PACK';
  return '<div class="f2fp-search"><label class="f2fp-search-label" title="' + help + '">' + label + '</label>'
    + '<input type="text" class="f2fp-q" id="f2fpQuery" spellcheck="false" '
    + 'placeholder="' + example + '">'
    + '<label class="f2fp-scope"><input type="checkbox" id="f2fpScopeVariant" '
    + 'checked> this variant only</label>' + '<div class="f2fp-results" id="f2fpResults"></div></div>';
}

// A failed request is logged and shown as an alert; an ok:true reply with an error is the reader's bad regex.
function f2fpSearchReplyHtml(res, ex) {
  if (!res || res.ok === false) {
    return f2fpFailHtml('alias search request failed', (res && res.error) || 'no usable reply from /api/f2fp_search');
  }
  return f2fpResultsHtml(res, ex);
}

function f2fpResultsHtml(res, ex) {
  if (!res) return '';
  if (res.error) { return '<div class="f2fp-res-err">' + escapeHtml(res.error) + '</div>'; }
  if (!res.available) { return '<div class="f2fp-res-none">' + escapeHtml(res.reason || 'no layer data') + '</div>'; }
  if (!res.matched) {
    return '<div class="f2fp-res-none">0 of ' + (res.variants_scanned || 0) + ' variant(s) scanned matched '
      + '<code>' + escapeHtml(res.pattern) + '</code> — that is a measured '
      + 'zero over the exhaustive Layer 0 map, not a missing index.</div>';
  }
  const rows = (res.results || []).map(h =>
    '<tr><td><code class="f2fp-alias-text">' + escapeHtml(h.alias) + '</code></td>'
    + '<td class="f2fp-res-vk">' + escapeHtml(h.variant) + '</td>' + '<td class="f2fp-res-enc"'
    + (h.encodings > 1 ? ' title="' + escapeHtml(F2FP_CLASS_TIP.ALIAS) + '"' : '') + '>' + (h.encodings > 1
      ? '<span class="f2fp-chip f2fp-alias">ALIAS ×' + h.encodings + '</span>' : '1') + '</td></tr>').join('');
  const more = res.matched > res.returned ? '<div class="f2fp-res-more">showing ' + res.returned + ' of '
      + res.matched.toLocaleString() + ' matches</div>' : '<div class="f2fp-res-more">' + res.matched.toLocaleString() + ' match(es)</div>';
  return more + '<table class="f2fp-res"><tbody>' + rows + '</tbody></table>';
}

// Legal = in the exhaustive Layer 0 map, not "a rule permits it".
function f2fpComboHtml(combo) {
  if (!combo || !combo.available) return '';
  const cur = combo.current || {};
  const head = '<div class="f2fp-combo-head">' + '<code class="f2fp-alias-text' + (cur.legal ? '' : ' f2fp-bad') + '">'
    + escapeHtml(cur.alias || '') + '</code>' + (cur.legal ? '<span class="f2fp-chip' + (cur.encodings > 1 ? ' f2fp-alias' : '')
        + '" title="' + escapeHtml(cur.encodings > 1 ? F2FP_CLASS_TIP.ALIAS : 'present in the exhaustive Layer 0 map') + '">'
        + (cur.encodings > 1 ? 'ALIAS ×' + cur.encodings : 'legal') + '</span>' : '<span class="f2fp-chip f2fp-illegal" title="'
        + escapeHtml(F2FP_CLASS_TIP.ILLEGAL) + '">ILLEGAL</span>') + '</div>';
  const rows = (combo.axes || []).map(ax => {
    const opts = (ax.options || []).map(o => {
      const label = o.token === null ? '— elided' : o.token;
      const sel = (o.token === ax.selected) ? ' f2fp-opt-on' : '';
      const cls = o.legal ? '' : ' f2fp-opt-illegal';
      const tip = o.legal ? o.alias + (o.encodings > 1 ? ' (' + o.encodings + ' encodings)' : '')
        : 'ILLEGAL — ' + o.alias + ' is absent from the Layer 0 map';
      return '<button type="button" class="f2fp-opt' + sel + cls + '" data-axis="' + ax.index + '" data-token="'
        + escapeHtml(o.token === null ? '' : o.token) + '" title="'
        + escapeHtml(tip) + '"' + (o.legal ? '' : ' disabled') + '>' + escapeHtml(label) + '</button>';
    }).join('');
    const cell = ax.blocked ? '<span class="f2fp-combo-blocked">'
        + escapeHtml(ax.blocked_reason || 'not assignable yet') + '</span>' : opts;
    const partners = (ax.coupled_with || []).map(p => p.axis).join(', ');
    return '<tr><th class="f2fp-combo-slot"' + (partners ? ' title="' + escapeHtml('COUPLED with ' + partners
        + ': changing this can invalidate those') + '"' : '') + '>slot' + ax.slot + (partners ? ' <span class="f2fp-combo-cpl">⇔</span>' : '')
      + '</th><td class="f2fp-combo-opts">' + cell + '</td></tr>';
  }).join('');
  return head + '<table class="f2fp-combo"><tbody>' + rows + '</tbody></table>';
}

function initF2fpCombo(box, ex) {
  const host = box.querySelector('#f2fpCombo');
  if (!host) return;
  let tokens = f2fpSeedTokens(ex);
  const load = () => {
    let url = '/api/f2fp_combo?' + archQuery().replace(/^&/, '') + '&tokens=' + encodeURIComponent(tokens.join('.'));
    url += '&vk=' + encodeURIComponent(ex.variant);
    if (ex.opcode) url += '&opcode=' + encodeURIComponent(ex.opcode);
    if (ex.mnemonic) url += '&mnemonic=' + encodeURIComponent(ex.mnemonic);
    host.setAttribute('data-pending', '1');
    fetchJsonOrNull(url, 'low').then(lifecycle.guard(combo => {
      host.removeAttribute('data-pending');
      host.innerHTML = !combo || combo.ok === false
        ? f2fpFailHtml('combination request failed', (combo && combo.error) || 'no usable reply from /api/f2fp_combo')
        : f2fpComboHtml(combo);
    })).catch(lifecycle.guard(err => {
      host.removeAttribute('data-pending');
      host.innerHTML = f2fpFailHtml('combination explorer failed to render', err);
    }));
  };
  lifecycle.listen(host, 'click', evt => {
    const btn = evt.target.closest('.f2fp-opt');
    if (!btn || btn.disabled) return;
    const i = Number(btn.dataset.axis);
    const tok = btn.dataset.token;
    while (tokens.length <= i) tokens.push('');
    tokens[i] = tok;
    while (tokens.length && !tokens[tokens.length - 1]) tokens.pop();
    load();
  });
  load();
}

function initF2fpSearch(box, ex) {
  const input = box.querySelector('#f2fpQuery');
  const scope = box.querySelector('#f2fpScopeVariant');
  const out = box.querySelector('#f2fpResults');
  if (!input || !out) return;
  let timer = null;
  const run = () => {
    const q = input.value;
    if (!q) { out.innerHTML = ''; return; }
    let url = '/api/f2fp_search?q=' + encodeURIComponent(q) + archQuery() + '&limit=40';
    if (scope && scope.checked) {
      url += '&vk=' + encodeURIComponent(ex.variant);
    } else if (ex.mnemonic) { url += '&mnemonic=' + encodeURIComponent(ex.mnemonic); }
    out.setAttribute('data-pending', '1');
    fetchJsonOrNull(url, 'low').then(lifecycle.guard(res => {
      if (input.value !== q) return;
      out.removeAttribute('data-pending');
      out.innerHTML = f2fpSearchReplyHtml(res, ex);
    })).catch(lifecycle.guard(err => {
      if (input.value !== q) return;
      out.removeAttribute('data-pending');
      out.innerHTML = f2fpFailHtml('alias search failed to render', err);
    }));
  };
  lifecycle.listen(input, 'input', () => {
    if (timer) lifecycle.cancelTimeout(timer);
    timer = lifecycle.timeout(run, 160);
  });
  if (scope) lifecycle.listen(scope, 'change', run);
}

// CSS max-heights rot when row metrics change (a stale one showed six rows in a "5-row view"), so measure
// the painted table and pin the window to N body rows.
function sizeRowWindow(el) {
  if (!el) return;
  let n = Number(el.dataset?.rows);
  if (!Number.isFinite(n) || n <= 0) { el.style.maxHeight = ''; return; }
  // data-rows-short caps the window under 950px tall (an inline style overrode the CSS media query).
  const nShort = Number(el.dataset?.rowsShort);
  if (Number.isFinite(nShort) && nShort > 0 &&
      window.matchMedia('(max-height: 950px)').matches) n = Math.min(n, nShort);
  const table = el.querySelector('table');
  const body = table?.tBodies?.[0];
  if (!body || !body.rows.length) return;
  const head = table.tHead ? table.tHead.getBoundingClientRect().height : 0;
  if (body.rows.length <= n) { el.style.maxHeight = ''; return; }
  // Row heights vary: the top of row n is the height of the first n rows.
  const cut = body.rows[n].getBoundingClientRect().top
            - body.rows[0].getBoundingClientRect().top;
  if (!(cut > 0)) return;
  el.style.maxHeight = `${Math.ceil(head + cut)}px`;
}

export { attestArchIndex, attestAvailable, attestCell, attestMatrixRow, axisMatrix, axisSuppressed,
  decorateAttestModifiers, decorateFieldOptionsReal, ensureAttestHex, evidenceSuppressedPillsHtml,
  paintF2fpDecodeRow, renderAttestDecodeRow, sizeRowWindow, updateAttestForVariant, updateF2fpForVariant,
  variantAttestPass };
