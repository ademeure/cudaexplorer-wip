// Modifier groups: factoring, the variant matrix and the modifier landscape.
import { MOD_CAT_PREVIEW_ROWS, MX_MODS_CAP, VARIANT_CATALOG_ROWS, archCapability, escapeHtml,
  isPlaceholderToken, lifecycle, offSentence, placeholderKind, state } from './core.js';
import { postJson, pushNav, replaceNav, setInsn } from './nav.js';
import { hoverLatch } from './cutile.js';
import { archBody, displayArch } from './arch.js';
import { formatBitWindows, formatRoutingText, goldCellHtml, operandKindFamily, renderDetail, rwMatrixCell,
  rwWidthSuffix, synthProvenanceChip, variantSearchBlob } from './detail.js';
import { attestArchIndex, attestAvailable, attestCell, attestMatrixRow, decorateAttestModifiers,
  evidenceSuppressedPillsHtml, sizeRowWindow, variantAttestPass } from './evidence.js';
import { modcomboAddToken } from './modcombo.js';
import { renderBitmapView } from './decode.js';
import { SASS_REG_KIND_RE, stripSassGuard } from './sass_tokens.js';

// {HI.U32.X, HI.X} means HI/X are constant and only U32 is field-controlled. `runs` keeps adjacency only
// when it holds in every value, giving [HI, X].
function modifierGroupDomainComplete(g) {
  const width = groupWindows(g).reduce((n, w) => n + Number(w[1] || 0), 0);
  // Learned head fields are bounded: never infer "always" from a giant sparse table.
  if (!Number.isInteger(width) || width < 0 || width > 16) return false;
  const size = 2 ** width;
  const values = g.values || {};
  if (Object.keys(values).length !== size) return false;
  for (let i = 0; i < size; i++)
    if (!Object.prototype.hasOwnProperty.call(values, String(i))) return false;
  return true;
}

function factorCompleteModifierGroup(g) {
  if (!g) return null;
  // A sparse table says nothing about omitted encoded values.
  if (!modifierGroupDomainComplete(g)) return null;
  const entries = Object.entries(g.values || {}).map(([value, raw]) => ({ value, raw: String(raw ?? ''),
                             parts: String(raw ?? '').split('.').filter(Boolean) }));
  if (!entries.length || entries.some(e => !e.parts.length)) return null;

  const real = entries.map(e => e.parts.filter(t => !isPlaceholderToken(t)));
  let common = real[0].slice();
  const lcs = (a, b) => {
    const dp = Array.from({ length: a.length + 1 }, () =>
      new Uint16Array(b.length + 1));
    for (let i = a.length - 1; i >= 0; i--) {
      for (let j = b.length - 1; j >= 0; j--) { dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]); }
    }
    const out = [];
    for (let i = 0, j = 0; i < a.length && j < b.length;) {
      if (a[i] === b[j]) { out.push(a[i]); i++; j++; }
      else if (dp[i + 1][j] >= dp[i][j + 1]) i++;
      else j++;
    }
    return out;
  };
  for (let i = 1; i < real.length && common.length; i++)
    common = lcs(common, real[i]);
  if (!common.length) return null;

  // Match back to every original value so placeholder tokens split adjacency runs.
  const positions = [];
  const residual = {};
  for (const e of entries) {
    const pos = []; let at = 0;
    for (const token of common) {
      while (at < e.parts.length && e.parts[at] !== token) at++;
      if (at >= e.parts.length) return null;
      pos.push(at++);
    }
    positions.push(pos);
    const used = new Set(pos);
    residual[e.value] = e.parts.filter((_t, i) => !used.has(i)).join('.');
  }
  const runs = [];
  for (let i = 0; i < common.length; i++) {
    const adjacent = i > 0 && positions.every(p => p[i] === p[i - 1] + 1);
    if (adjacent) runs[runs.length - 1].push(common[i]);
    else runs.push([common[i]]);
  }
  return { constants: common, runs: runs.map(r => r.join('.')),
           residual, entries };
}

function factorSynthHeadGroup(g) { return g?.role === 'synth_head' ? factorCompleteModifierGroup(g) : null; }

function variantSemanticConstants(v) {
  const out = [], seen = new Set();
  for (const token of (Array.isArray(v.constant_modifiers) ? v.constant_modifiers : [])) {
    const t = String(token);
    if (t && !seen.has(t)) { seen.add(t); out.push({ token: t, source: 'schema' }); }
  }
  for (const g of (v.modifier_groups || [])) {
    const factored = factorCompleteModifierGroup(g);
    if (!factored) continue;
    for (const token of factored.constants) {
      if (!seen.has(token)) {
        seen.add(token);
        out.push({ token,
                   source: g.role === 'synth_head' ? 'synth_head' : 'modifier_group',
                   role: g.role || 'modifier field', bits: groupBitsLabel(g),
                   nVals: factored.entries.length });
      }
    }
  }
  return out;
}

// Sparse tables contribute no constants.
function effectiveConstantGroupTokens(vv) {
  const out = [];
  const seen = new Set();
  for (const g of (vv.modifier_groups || [])) {
    if (g.role === 'synth_head') continue;
    const factored = factorCompleteModifierGroup(g);
    if (!factored) continue;
    for (const token of factored.constants) {
      if (seen.has(token)) continue;
      seen.add(token);
      out.push({ token, bits: groupBitsLabel(g),
                 role: g.role || null, nVals: factored.entries.length });
    }
  }
  return out;
}

let _mxGsOpen = false;

function renderVariantMatrix(op, selectedKey) {
  const maxOps = op.variants.reduce(
    (m, v) => Math.max(m, (v.operands || []).length), 0);
  // Byte-identical twins under different keys (learner residue) are marked, or they read as a rendering bug.
  const dupOf = new Map();
  {
    const seen = new Map();
    for (const vv of op.variants) {
      const sig = JSON.stringify([vv.opcode_parts, vv.reserved_bits,
        vv.predicate, vv.operands, vv.flags, vv.modifier_groups,
        vv.constant_modifiers, vv.conditional_modifiers]);
      if (seen.has(sig)) dupOf.set(vv.key, seen.get(sig));
      else seen.set(sig, vv.key);
    }
  }
  // Constants: direct (solid) and factored from every value of a complete field (dotted). Conditional
  // flags are editable fields, never variant constants.
  const anyCmods = op.variants.some(vv =>
    variantSemanticConstants(vv).length);
  const anyGold = op.variants.some(vv => vv.gold_rows);
  // Absent attestation means no column, not a column of dashes.
  const anyAtt = attestAvailable();
  const archPart = state.arch ? `arch:${encodeURIComponent(state.arch)}/` : '';
  // Class-toggled at apply time so it composes with the text filter and survives sorts.
  const attFilterHtml = anyAtt ? (() => {
    const archIdx = attestArchIndex(state.arch);
    const mode = state.variantAttestFilter || 'all';
    const btn = (m, label, title, dis = false) =>
      `<button class="mx-af${mode === m ? ' active' : ''}" data-af="${m}"${dis ? ' disabled' : ''}${title ? ` title="${escapeHtml(title)}"` : ''}>${escapeHtml(label)}</button>`;
    return `<span class="mx-attfilter">${
      btn('all', 'all', '')}${
      btn('any', 'real · any SM', 'Only variants a real compiler emitted on at least one attested SM (corpus_attest native caches)')}${
      btn('this', `real · ${displayArch(state.arch)}`,
        archIdx < 0 ? `${displayArch(state.arch)} publishes no attestation artifact, so per-SM filtering is unavailable here`
          : `Only variants a real compiler emitted on ${displayArch(state.arch)} (corpus_attest native caches)`,
        archIdx < 0)}<span class="mx-af-count"></span></span>`;
  })() : '';
  // Always rendered: it drives the bit editor's per-arch fan-out.
  const crossSmHtml = `<label class="mx-crosssm" title="Decode the bit editor's current 128 bits on every other known SM: our schema decode and nvdisasm side by side, with a per-arch match verdict. One batched request per settled decode, cached per bit pattern. Lasts for this session."><input type="checkbox"${state.crossSmDecode ? ' checked' : ''}> cross-SM decode</label>`;

  const rows = op.variants.map((vv, idx) => {
    const opc = vv.opcode?.value;
    const opcHex = opc != null ? '0x' + opc.toString(16).padStart(3, '0') : '—';
    const rwRec = state.rwAnn ? state.rwAnn[vv.key] : null;
    const cells = [];
    for (let i = 0; i < maxOps; i++) {
      // Positional: a sentinel-suppressed predicate takes its own slot when set and shares its `index` with
      // the displaced operand, so an index-keyed lookup hid it.
      const o = (vv.operands || [])[i];
      if (o) {
        const kind = (o.kind || '?');
        const fam = operandKindFamily(kind);
        const a = rwRec?.operands?.[i] || null;
        const cell = rwMatrixCell(kind, a, o.emit);
        // Display-only: an address with a zero immediate collapses to the immediate-free form (degree sign).
        const collapsesTo = { RI: 'R', RURI: 'RUR', URI: 'UR' }[kind];
        const note = collapsesTo
          ? ` <span class="mx-eqv" title="≡ ${collapsesTo} when the immediate is 0 (the +0x0 offset is elided)">°</span>` : '';
        let tip = collapsesTo ? `[${i}] ${kind} — same op as ${collapsesTo} when its immediate is 0` : `[${i}] ${kind}`;
        const bareTip = tip;
        if (cell.rw) {
          const roleTxt = cell.rw === 'W' ? 'written (+)' : cell.rw === 'RW' ? 'read+written (!)' : 'read (plain)';
          const varies = Number.isFinite(a.width_min) &&
            Number.isFinite(a.width_max) && a.width_min !== a.width_max;
          const wsuf = rwWidthSuffix(a);
          tip += ` — ${roleTxt}${wsuf ? `, register width ${wsuf}` : ''}` +
            (varies ? " (varies with this variant's modifier combos — width-selecting modifiers like .64/.128)" : '') +
            ` · ${rwRec.source === 'synth' ? 'oracle rw_synth probe' : `corpus n=${a.n}`}`;
        }
        if (o.emit === 'nonsentinel') {
          tip += ' — (optional): encoded but printed only when it is not the sentinel (PT/RZ); the variant key names the suppressed form';
        } else if (o.emit === 'nonzero') { tip += ' — (optional): encoded but printed only when non-zero'; }
        cells.push(
          `<td class="mx-kind mx-k-${fam}" data-rw="${cell.rw}"${tip === bareTip ? '' : ` title="${escapeHtml(tip)}"`}>${cell.text}${note}</td>`);
      } else { cells.push('<td class="mx-empty"></td>'); }
    }

    // Capped at MX_MODS_CAP chips plus "+N".
    let cmodCell = '';
    if (anyCmods) {
      const cm = variantSemanticConstants(vv);
      // The dotted border is the tier marker; provenance stays in the tooltip.
      const chips = cm.map(e => ({
        text: `.${e.token}`,
        html: `<span class="mo-chip mo-const ${e.source === 'schema' ? 'mx-cmod' : 'mx-gmod'}"${e.source === 'schema' ? '' : ' style="border-style:dotted"'} title="${escapeHtml(e.source === 'schema'
          ? `Always printed by this variant: not bit-encoded, part of the variant's identity`
          : `Every encoded value of ${e.role} prints .${e.token}: factored from all ${e.nVals} complete-domain values at bits ${e.bits}`)}">.${escapeHtml(e.token)}</span>`,
      }));
      const shown = chips.slice(0, MX_MODS_CAP);
      const more = chips.length > shown.length
        ? `<span class="mx-mods-more" style="font-size:10px;color:var(--fg-2);margin-left:2px" title="${escapeHtml(chips.slice(MX_MODS_CAP).map(c => c.text).join('  '))}">+${chips.length - shown.length}</span>`
        : '';
      const body = shown.map(c => c.html).join('') + more;
      cmodCell = `<td class="mx-cmods">${body || '<span class="mx-route-none" title="no constant modifiers — the plain form">·</span>'}</td>`;
    }

    const gold = anyGold ? goldCellHtml(vv) : { html: '', sort: 0 };

    const att = anyAtt ? attestCell(vv.key) : { html: '', sort: -1 };

    const cov = state.perVariantCov?.[vv.key];
    let evHtml = '<span class="mx-ev none">—</span>';
    let evPass = 0;
    if (cov && Object.keys(cov).length) {
      const pass = (cov.PASS || 0) + (cov.BRANCH_PC_DIFF_ONLY || 0);
      const total = pass + (cov.MISMATCH || 0);
      if (total > 0) {
        evPass = pass;
        const pct = pass / total;
        const cls = pct >= 1 ? 'pass' : (pct > 0.5 ? 'mid' : 'fail');
        evHtml = `<span class="mx-ev ${cls}">${pass.toLocaleString()}/${total.toLocaleString()}</span>`;
      }
    }

    const active = vv.key === selectedKey ? ' active' : '';
    const vkHref = `#${archPart}${encodeURIComponent(op.name)}/v:${encodeURIComponent(vv.key)}`;
    const routeTip = `routing: ${formatRoutingText(vv)
      || '(none — decodes apart by other machinery: operand structure, reserved bits, value routing)'}`;
    return `<tr class="variant-row${active}" data-key="${escapeHtml(vv.key)}" data-idx="${idx}"
        data-opc="${opc ?? -1}" data-gold="${gold.sort}" data-ev="${evPass}" data-att="${att.sort}">
      <td class="mx-idx">${idx + 1}</td>
      <td class="mx-opc"><code>${opcHex}</code></td>
      <td class="mx-vk"><a href="${vkHref}" title="${escapeHtml(routeTip)}">${escapeHtml(vv.key)}</a>${synthProvenanceChip(vv)}${dupOf.has(vv.key) ? `<span class="mx-dup" title="Byte-identical to ${escapeHtml(dupOf.get(vv.key))}: two learner probe shapes converged to one structure (the key suffix is naming residue). Scheduled for schema-side dedup.">≡ dup</span>` : ''}</td>
      ${cmodCell}
      ${cells.join('')}
      ${gold.html}
      ${att.html}
      <td class="mx-ev-cell">${evHtml}</td>
    </tr>`;
  }).join('');

  const opHeaders = [];
  for (let i = 0; i < maxOps; i++) opHeaders.push(
    `<th class="mx-col-op" title="Operand [${i}]. + written · ! read+written · plain read · ×N register width · ×a-b varies by modifiers · (x) optional, printed only when not the sentinel or zero">[${i}]</th>`);

  const filterHtml = op.variants.length > 10 ? `
    <span class="mx-toolbar">
      <input class="mx-filter" type="search" placeholder="filter ${op.variants.length} variants… (key · operand kind · modifier token)"
             spellcheck="false" autocomplete="off" aria-label="Filter variants">
      <span class="mx-filter-count"></span>
    </span>` : '';

  return `<div class="variant-matrix-caption">${op.variants.length} variant${op.variants.length === 1 ? '' : 's'}${op.synthFolded ? ` <span class="mx-fold-note" title="Learner-synthesized twins that share (opcode, signature) with a real variant are folded into it. Deep links to them land on the real form.">&middot; ${op.synthFolded} synth twin${op.synthFolded === 1 ? '' : 's'} folded</span>` : ''} <details class="mx-gs"${_mxGsOpen ? ' open' : ''}><summary class="mx-getstarted">getting started?</summary><div class="mx-gs-body">
    <p><b>Every row is one variant</b> — one distinct encoding of this opcode. Click a row to inspect it; click a column header to sort. Every variant key is a deep link: copy the address bar to share exactly this variant on this SM.</p>
    <ul>
      <li><b>GOLD</b> counts historical observations credited to this variant when the schema was learned.</li>
      <li><b>ATTEST</b> records which architectures have compiler evidence for this variant.</li>
      <li><b>EVIDENCE</b> counts rows that rebuilt bit for bit during a separate audit, where available.</li>
    </ul>
    <p>Each count comes from a separate measurement. Corpus Search counts hits in the examples available here. The filter box matches variant keys, operand kinds and modifier tokens.</p>
    <p><b>Operand-cell grammar:</b> <code>+</code> written · <code>!</code> read+written · plain read · <code>×N</code> register width · <code>×a–b</code> varies by modifiers · <code>(x)</code> optional operand.</p>
  </div></details>${attFilterHtml}${evidenceSuppressedPillsHtml()}${crossSmHtml}${filterHtml}</div>
  <div class="variant-matrix-wrap" data-op="${escapeHtml(op.name)}" data-rows="${state.variantCatalogRows || VARIANT_CATALOG_ROWS}" data-rows-short="8">
    <table class="variant-matrix">
      <thead>
        <tr>
          <th class="mx-col-idx mx-sortable" data-mxsort="idx" title="Evidence rank: gold rows, descending">#</th>
          <th class="mx-col-opc mx-sortable" data-mxsort="opc">opcode</th>
          <th class="mx-col-vk" title="Variant key. Hover one for its routing bits: variant_bit windows beyond the opcode.">key</th>
          ${anyCmods ? '<th class="mx-col-cmods" title="Solid chips: declared constants. Dotted chips: tokens found in every value of a complete encoded field (hover a chip for the field), including shared suffixes around optional middle tokens.">constants</th>' : ''}
          ${opHeaders.join('')}
          ${anyGold ? '<th class="mx-col-gold mx-sortable" data-mxsort="gold" title="Corpus rows credited to this variant when the schema was learned (schema.json gold_rows): a learning-time count. Independent of Evidence: a variant can have gold but no current Evidence (learned against a different corpus), or Evidence but no gold (a synthesized routing node never credited gold rows at learning).">gold</th>' : ''}
          ${anyAtt ? `<th class="mx-col-att mx-sortable" data-mxsort="att" title="Corpus attestation, relative to the SM you're browsing. “${escapeHtml(state.arch)} ✓”: a real compiler emitted this variant on ${escapeHtml(state.arch)} · “other SMs”: emitted only on other arches (hover names them) · “oracle-only”: accepted by nvdisasm, never emitted by a real compiler · “—”: no artifact.">attest</th>` : ''}
          <th class="mx-col-ev mx-sortable" data-mxsort="ev" title="Fraction of rows that rebuilt bit for bit in a historical audit, if one is available for this schema.">evidence</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  </div>`;
}

function renderMergedKeys(op) {
  if (!op.merged?.length) return '';
  const archPart = state.arch ? `arch:${encodeURIComponent(state.arch)}/` : '';
  const items = op.merged.map(m => {
    const href = `#${archPart}${encodeURIComponent(op.name)}/v:${encodeURIComponent(m.into)}`;
    const tip = `Merged during schema generation${m.reason ? ` (${String(m.reason).replace(/_/g, ' ')})` : ''}: a tombstone, not a decodable variant. Deep links to it land on the target.`;
    return `<li title="${escapeHtml(tip)}"><code>${escapeHtml(m.key)}</code> → <a href="${href}">${escapeHtml(m.into)}</a></li>`;
  }).join('');
  return `<div class="mx-merged-details"><h4>${op.merged.length} merged key${op.merged.length === 1 ? '' : 's'}</h4><ul>${items}</ul></div>`;
}

// Class-toggled so it composes with the text filter, which owns tr.style.display.
function applyVariantAttestFilter(scope) {
  if (!scope) return;
  // Without the matrix there is no filter UI: never let a stale mode hide every row.
  const mode = attestAvailable() ? (state.variantAttestFilter || 'all') : 'all';
  const archIdx = attestArchIndex(state.arch);
  let shown = 0, total = 0;
  scope.querySelectorAll('.variant-row').forEach(tr => {
    const pass = variantAttestPass(mode, attestMatrixRow(tr.dataset.key), archIdx);
    tr.classList.toggle('mx-af-hidden', !pass);
    total++;
    if (pass) shown++;
  });
  const count = scope.querySelector('.mx-af-count');
  if (count) {
    count.textContent = mode === 'all' ? '' : `${shown}/${total} real`;
  }
  scope.querySelectorAll('.mx-af').forEach(b =>
    b.classList.toggle('active', b.dataset.af === mode));
}

// 'native' for a modified or non-primary click on the vk anchor; 'select' otherwise.
function variantRowClickMode(evt, inAnchor) {
  if (inAnchor && (evt.button !== 0 || evt.metaKey || evt.ctrlKey || evt.shiftKey || evt.altKey)) return 'native';
  return 'select';
}

function bindVariantMatrix(op) {
  const wrap = document.querySelector('.variant-matrix-wrap');
  if (!wrap) return;
  sizeRowWindow(wrap);
  const scope = wrap.closest('.variant-catalog-section') || wrap;
  const tbody = wrap.querySelector('tbody');
  wrap.querySelectorAll('.variant-row').forEach(t => {
    lifecycle.listen(t, 'click', (e) => {
      // The vk cell is an <a> so copy-link and middle-click deep-link.
      const inAnchor = !!e.target.closest('a');
      if (variantRowClickMode(e, inAnchor) === 'native') return;
      if (inAnchor) e.preventDefault();
      // A picked variant opens on its own bits.
      setInsn(null);
      state.selectedVariant = t.dataset.key;
      renderDetail();
      if (state.view === 'bits') renderBitmapView();
      replaceNav();
    });
  });
  const inp = scope.querySelector('.mx-filter');
  if (inp) {
    const count = scope.querySelector('.mx-filter-count');
    lifecycle.listen(inp, 'input', () => {
      const q = inp.value.trim().toLowerCase();
      let shown = 0;
      wrap.querySelectorAll('.variant-row').forEach(tr => {
        const vv = op.variants.find(x => x.key === tr.dataset.key);
        const hit = !q || (vv && (vv._blob || (vv._blob = variantSearchBlob(vv))).includes(q));
        tr.style.display = hit ? '' : 'none';
        if (hit) shown++;
      });
      if (count) count.textContent = q ? `${shown}/${op.variants.length}` : '';
    });
  }
  wrap.querySelectorAll('th[data-mxsort]').forEach(th => {
    const button = document.createElement('button');
    button.type = 'button'; button.textContent = th.textContent;
    button.setAttribute('aria-label', 'Sort by ' + (th.dataset.mxsort === 'idx' ? '# (evidence rank)' : th.textContent));
    th.replaceChildren(button); th.setAttribute('aria-sort', 'none');
    lifecycle.listen(th, 'click', () => {
      const key = th.dataset.mxsort;
      const dir = wrap.dataset.sortKey === key ? (wrap.dataset.sortDir === 'desc' ? 'asc' : 'desc')
        : ((key === 'gold' || key === 'ev' || key === 'att') ? 'desc' : 'asc');
      wrap.dataset.sortKey = key;
      wrap.dataset.sortDir = dir;
      const rows = [...tbody.querySelectorAll('.variant-row')];
      const sign = dir === 'asc' ? 1 : -1;
      rows.sort((a, b) => sign * ((Number(a.dataset[key]) || 0) - (Number(b.dataset[key]) || 0)));
      for (const r of rows) tbody.appendChild(r);
      wrap.querySelectorAll('th[data-mxsort]').forEach(h => {
        h.classList.toggle('mx-sorted', h === th);
        h.classList.toggle('mx-sorted-asc', h === th && dir === 'asc');
        h.setAttribute('aria-sort', h === th ? (dir === 'asc' ? 'ascending' : 'descending') : 'none');
      });
    });
  });
  const gs = scope.querySelector('.mx-gs');
  if (gs) lifecycle.listen(gs, 'toggle', () => { _mxGsOpen = gs.open; });
  // The mode lives in state, so every re-render re-evaluates it against the current arch's attest column.
  scope.querySelectorAll('.mx-af').forEach(b => {
    lifecycle.listen(b, 'click', () => {
      if (b.disabled) return;
      state.variantAttestFilter =
        (b.dataset.af === 'any' || b.dataset.af === 'this') ? b.dataset.af : 'all';
      applyVariantAttestFilter(scope);
      pushNav();
    });
  });
  // Session-local; the toggle applies to the current bits.
  const xsm = scope.querySelector('.mx-crosssm input');
  if (xsm) {
    lifecycle.listen(xsm, 'change', () => {
      state.crossSmDecode = xsm.checked;
      const box = document.getElementById('detailBitlayout');
      if (box && box._crossSmRefresh) box._crossSmRefresh();
    });
  }
  lifecycle.listen(scope.querySelector('[data-catalog="variants"]'), 'click', e => {
    const all = state.variantCatalogRows !== 'all';
    state.variantCatalogRows = all ? 'all' : VARIANT_CATALOG_ROWS;
    wrap.dataset.rows = state.variantCatalogRows;
    e.currentTarget.textContent = all ? 'Use scroll window' : 'Expand all rows';
    e.currentTarget.setAttribute('aria-expanded', String(all));
    sizeRowWindow(wrap);
  });
  applyVariantAttestFilter(scope);
}

function restoreMatrixState(saved) {
  const wrap = document.querySelector('.variant-matrix-wrap');
  if (!wrap) return;
  const scope = wrap.closest('.variant-catalog-section') || wrap;
  if (saved.filter) {
    const inp = scope.querySelector('.mx-filter');
    if (inp) { inp.value = saved.filter; inp.dispatchEvent(new Event('input')); }
  }
  if (saved.sortKey) {
    const th = wrap.querySelector(`th[data-mxsort="${saved.sortKey}"]`);
    if (th) {
      th.click();
      if (wrap.dataset.sortDir !== saved.sortDir) th.click();
    }
  }
  wrap.scrollTop = saved.top;
  wrap.scrollLeft = saved.left;
}

// Collapse state lives outside #detailInner, so choosing a variant never forgets what the reader opened.
function bindCollapsibles(root) {
  if (!root) return;
  const bind = (el, h) => {
    if (el.dataset.nocollapse != null) return;
    let key = el.dataset.collapseKey;
    if (!key) {
      const raw = (h.childNodes[0]?.textContent || h.textContent || 'section') .trim().toLowerCase();
      key = 'heading:' + raw.replace(/\([^)]*\)|\d+/g, '').replace(/[^a-z]+/g, '-');
      el.dataset.collapseKey = key;
    }
    el.classList.toggle('sec-collapsed', state.collapsedSections.has(key));
    if (el.dataset.collapseBound) return;
    el.dataset.collapseBound = '1';
    const label = document.createElement('button');
    label.type = 'button'; label.className = 'section-toggle';
    const titleNode = h.firstChild;
    label.textContent = titleNode?.textContent?.trim() || 'Details';
    if (titleNode) titleNode.replaceWith(label); else h.prepend(label);
    label.setAttribute('aria-expanded', String(!el.classList.contains('sec-collapsed')));
    lifecycle.listen(label, 'click', () => {
      const closed = el.classList.toggle('sec-collapsed');
      label.setAttribute('aria-expanded', String(!closed));
      if (closed) state.collapsedSections.add(key);
      else state.collapsedSections.delete(key);
    });
  };
  root.querySelectorAll('.section > h3').forEach(h => bind(h.parentElement, h));
  root.querySelectorAll('.section-group > .section-group-head > h3').forEach(h =>
    bind(h.closest('.section-group'), h));
}

// One document-level listener: a per-render listener would leak.
let _mlPinned = null;
let _mlUnpinBound = false;
function _mlUnpin() {
  if (!_mlPinned) return;
  _mlPinned.classList.remove('ml-pinned');
  _mlPinned = null;
  document.querySelectorAll('.variant-row.mx-dim') .forEach(mr => mr.classList.remove('mx-dim'));
}

function bindModifierLandscapeHover(root) {
  if (!root) return;
  _mlPinned = null;
  const rows = () => root.querySelectorAll('.variant-row');
  const vkeysOf = tr => { try { return new Set(JSON.parse(tr.dataset.vkeys)); } catch { return null; } };
  const applyDim = have =>
    rows().forEach(mr => mr.classList.toggle('mx-dim', !have.has(mr.dataset.key)));
  const clearDim = () => rows().forEach(mr => mr.classList.remove('mx-dim'));
  // Click-to-pin holds a row until clicked again or elsewhere. The plus pushes the token into the tray and
  // must not also pin.
  lifecycle.listen(root.querySelector('[data-catalog="modifiers"]'), 'click', () => {
    state.modCatMode = state.modCatMode === 'all' ? MOD_CAT_PREVIEW_ROWS : 'all';
    refreshModifierCatalog(state.arch || state.archPrimary, state.selectedOp, true);
  });
  root.querySelectorAll('.ml-combo-add').forEach(btn => {
    lifecycle.listen(btn, 'click', e => {
      e.stopPropagation();
      modcomboAddToken(btn.dataset.tok);
      const group = document.getElementById('modcomboGroup');
      if (group?.classList.contains('sec-collapsed')) group.querySelector('.section-toggle')?.click();
      const panel = document.querySelector('#detailInner .modcombo-panel');
      if (panel) panel.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    });
  });
  // A re-render drops the old latch, so a pending preview cannot land on the new rows.
  if (root._mlHover) root._mlHover.now();
  const hover = root._mlHover = hoverLatch(tr => {
    const have = tr ? vkeysOf(tr) : _mlPinned && vkeysOf(_mlPinned);
    if (have) applyDim(have);
    else if (!tr) clearDim();
  }, { warms: false });
  root.querySelectorAll('.ml-row').forEach(tr => {
    lifecycle.listen(tr, 'mouseenter', () => hover.set(tr));
    lifecycle.listen(tr, 'mouseleave', () => hover.set(null));
    lifecycle.listen(tr, 'click', () => {
      if (_mlPinned === tr) { _mlUnpin(); return; }
      if (_mlPinned) _mlPinned.classList.remove('ml-pinned');
      _mlPinned = tr;
      tr.classList.add('ml-pinned');
      const have = vkeysOf(tr);
      if (have) applyDim(have);
    });
  });
  if (!_mlUnpinBound) {
    _mlUnpinBound = true;
    lifecycle.listen(document, 'click', e => {
      if (e.target instanceof Element && e.target.closest('.ml-row')) return;
      _mlUnpin();
    });
  }
}

// One entry per printed token merged across variants, so a modifier at different bit positions counts
// once. "Used" = schema value_seen, modifier_names.json counts, corpus_attest token rows, or for constants
// the carrying variant's coverage. Map<token, {vks, any}>.
function buildModifierUsage(op, ctx) {
  const usage = new Map();
  const touch = (raw, vk) => {
    for (const token of String(raw || '').split('.')) {
      if (!token || isPlaceholderToken(token)) continue;
      let r = usage.get(token);
      if (!r) usage.set(token, r = { vks: new Set(), any: false });
      r.any = true;
      if (vk) r.vks.add(vk);
    }
  };
  const observed = ctx?.observed || null;
  const att = ctx?.att || null;
  const cov = ctx?.cov || null;
  for (const vv of op.variants) {
    if (Number(cov?.[vv.key]?.total || 0) > 0) { for (const e of variantSemanticConstants(vv)) touch(e.token, vv.key); }
    for (const { g } of collectVariantGroups(vv)) {
      const factored = factorCompleteModifierGroup(g);
      if (factored) {
        // value_seen proves a carrying row without the coverage artifact.
        for (const val of g.value_seen || []) {
          for (const token of factored.constants) touch(token, vv.key);
          touch(factored.residual[String(val)], vv.key);
        }
        continue;
      }
      if (g.role === 'synth_head') continue;
      const values = g.values || {};
      for (const val of g.value_seen || []) {
        const name = values[String(val)];
        if (name) touch(name, vv.key);
      }
    }
    const bv = observed?.by_variant?.[vv.key]?.counts;
    if (bv) for (const [t, n] of Object.entries(bv)) if (n > 0) touch(t, vv.key);
  }
  if (observed?.counts) { for (const [t, n] of Object.entries(observed.counts)) if (n > 0) touch(t, null); }
  if (att?.available && att.tokenRows) {
    for (const [t, n] of Object.entries(att.tokenRows)) {
      if (!(n > 0)) continue;
      touch(t, null);
      for (const vk of att.tokenVks?.[t] || []) touch(t, vk);
    }
  }
  return usage;
}

// 'this' = the corpus uses it here; 'op' = only a sibling variant does; '' = no corpus use in the opcode.
function modifierUsageKind(usage, name, vk) {
  let out = '';
  for (const token of String(name || '').split('.')) {
    if (!token || isPlaceholderToken(token)) continue;
    const r = usage.get(token);
    if (!r) continue;
    if (vk && r.vks.has(vk)) return 'this';
    if (r.any) out = 'op';
  }
  return out;
}

// The async attestObserved arrival flips the availability bit in the key.
let _modUsageCache = { key: null, usage: null };
function opcodeModifierUsage(op) {
  const att = state.attestObserved.get(`${state.arch}|${op.name}`);
  const observed = state.modNames?.[op.name] || null;
  const key = [state.arch, op.name, observed ? 1 : 0,
               att?.available ? 1 : 0, state.perVariantCov ? 1 : 0].join('|');
  if (_modUsageCache.key === key) return _modUsageCache.usage;
  const usage = buildModifierUsage(op,
    { observed, att, cov: state.perVariantCov || null });
  _modUsageCache = { key, usage };
  return usage;
}

function usageMarkHtml(u) {
  if (u === 'this')
    return '<span class="mu-mark mu-this" title="Corpus-used in this variant (value_seen, modifier_names or native attestation evidence)">●</span>';
  if (u === 'op')
    return '<span class="mu-mark mu-op" title="Corpus-unused in this variant, but used by other variants of this opcode (joined by token name)">◐</span>';
  return '<span class="mu-mark mu-none" title="Corpus-unused in every variant of this opcode">○</span>';
}

// One catalog row is one printed token, so orthogonal fields stay separate and compound SYNTH spellings
// cannot become rows. A top-level group fully inside an operand window is an operand sentinel.
function groupWindows(g) {
  if (Array.isArray(g?.bits) && g.bits.length) return g.bits;
  if (typeof g?.start === 'number' && typeof g?.len === 'number') { return [[g.start, g.len]]; }
  return [];
}

// Groups sharing bits are indexed jointly over the shared window and both cards badge it.
function groupOverlapNames(all) {
  const sets = all.map(g => {
    const s = new Set();
    for (const [st, ln] of groupWindows(g)) { for (let b = st; b < st + ln; b++) s.add(b); }
    return s;
  });
  const nameOf = (g) =>
    g.role || (g._operand != null ? `operand[${g._operand}] group` : null) || (g.id != null ? `group ${g.id}` : 'modifiers');
  return all.map((g, i) => {
    const others = [];
    for (let j = 0; j < all.length; j++) {
      if (j === i) continue;
      let hit = false;
      for (const b of sets[i]) if (sets[j].has(b)) { hit = true; break; }
      if (hit) others.push(nameOf(all[j]));
    }
    return others;
  });
}

function operandContainingGroup(v, g) {
  const wins = groupWindows(g);
  if (!wins.length) return null;
  for (const o of v.operands || []) {
    const obits = o.bits || [];
    if (wins.every(([st, ln]) => obits.some(([os, ol]) =>
      st >= os && st + ln <= os + ol))) return o;
  }
  return null;
}

function derivedSentinelsForOperand(v, operand) {
  const out = [];
  for (const g of v.modifier_groups || []) {
    if (operandContainingGroup(v, g)?.index !== operand.index) continue;
    for (const [value, name] of Object.entries(g.values || {})) {
      if (!name) continue;
      const tokens = String(name).split('.').filter(t => t && !isPlaceholderToken(t));
      if (tokens.length) out.push({ value: Number(value), tokens, role: g.role || '' });
    }
  }
  return out;
}

function collectVariantGroups(vv) {
  const out = [];
  for (const g of vv.modifier_groups || []) {
    const derived = operandContainingGroup(vv, g);
    out.push({
      owner: derived ? `operand[${derived.index}] sentinel` : 'top-level',
      derivedOperand: derived || null,
      g,
    });
  }
  for (const o of vv.operands || []) {
    if (o.modifier_group) out.push({ owner: `operand[${o.index}]`, g: o.modifier_group });
    for (const g of o.extra_modifier_groups || []) { out.push({ owner: `operand[${o.index}] post-modifier`, g }); }
  }
  return out;
}

function groupBitsLabel(g) {
  if (typeof g.start === 'number' && typeof g.len === 'number') { return formatBitWindows([[g.start, g.len]]); }
  if (Array.isArray(g.bits) && g.bits.length) { return formatBitWindows(g.bits); }
  return '?';
}

function flagCompatKey(vk, bit) { return `${state.arch || state.archPrimary}|${vk}|${bit}`; }

function flagCompatFor(vk, bit) { return state.flagCompat.get(flagCompatKey(vk, bit)) || null; }

function flagCompatSummary(rec) {
  if (!rec) return 'schema-declared; oracle check pending';
  if (rec.status === 'compatible') return 'oracle-compatible modifier';
  if (rec.status === 'off') return rec.note;
  if (rec.status === 'opcode-routing') {
    const a = rec.declared?.root || rec.our?.root || '?', b = rec.oracle?.root || '?';
    const ac = rec.declared?.count ?? rec.our?.count, bc = rec.oracle?.count;
    return `routing: ${a}→${b}${ac != null && bc != null ? `, operands ${ac}→${bc}` : ''}`;
  }
  if (rec.status === 'unmodeled-structural') {
    const a = (rec.our?.operands || []).join(',') || '?';
    const b = (rec.oracle?.operands || []).join(',') || '?';
    return `structural: operands ${a} → ${b}`;
  }
  return `schema-declared; oracle check inconclusive${rec.error ? ` (${rec.error})` : ''}`;
}

// Missing artifacts cannot establish absence.
function tokenEvidenceComplete(contract) {
  return !!(contract && (
    contract.complete === true || contract.token_evidence_complete === true
  ) && (
    contract.format === 'schema-active-token-carriers-v1' || contract.token_evidence_format === 'schema-active-token-carriers-v1'
  ));
}

function mlRiskChipHtml(cross, token, arch, localComplete = false) {
  // A legacy artifact measured mnemonic-head suffixes only: its missing operand and flag tokens are unknown, never zeros.
  if (!localComplete) {
    return `<span class="ml-corpus ml-corpus-na" title="Native-corpus token evidence for ${escapeHtml(arch)} does not cover every schema carrier (operand groups, flags, constants, conditional modifiers), so absence does not mean zero">? not fully measured</span>`;
  }
  const hits = cross ? Object.entries(cross.tokenRows?.[token] || {}).filter(([a, n]) => a !== arch && n > 0) : [];
  if (hits.length) {
    const lst = hits.map(([a, n]) => `${a}: ${n.toLocaleString()}`).join(' · ');
    return `<span class="ml-corpus ml-corpus-elsewhere" title="A real compiler emits this token on ${hits.length} other SM${hits.length === 1 ? '' : 's'} (${escapeHtml(lst)}; corpus_attest). Corpus usage, not an execution-safety verdict.">○ not observed on ${escapeHtml(arch)}</span>`;
  }
  const checked = cross ? (cross.completeArchs || []) : [];
  if (checked.length) {
    return `<span class="ml-corpus ml-corpus-unobserved ml-corpus-unobserved-any" title="Encodable in the schema, but no native real-cubin row carries this token on any fully measured attested SM (checked ${escapeHtml(checked.join(', '))}; corpus_attest). SMs without complete all-carrier evidence are unknown.">○ not observed on checked SMs</span>`;
  }
  return `<span class="ml-corpus ml-corpus-unobserved" title="Encodable in the schema, but no native real-cubin row carries this token on ${escapeHtml(arch)}${cross ? '' : ' (cross-SM attestation not loaded)'}">○ not observed</span>`;
}

function renderModifierLandscape(op) {
  const nVar = op.variants.length;
  const byToken = new Map();
  const touch = (token, vv, kind, bits, compat = null) => {
    if (!token || isPlaceholderToken(token)) return;
    let r = byToken.get(token);
    if (!r) {
      r = { token, kinds: new Set(), bits: new Set(), vkeys: new Set(), compat: [] };
      byToken.set(token, r);
    }
    r.kinds.add(kind);
    r.bits.add(bits);
    r.vkeys.add(vv.key);
    if (compat) r.compat.push(compat);
    return r;
  };
  for (const vv of op.variants) {
    for (const e of variantSemanticConstants(vv)) {
      touch(e.token, vv, 'constant', e.source !== 'schema'
        ? (String(e.bits || '').length ? `always (factored from ${e.bits})` : 'always (constant modifier — no bits)') : 'always');
    }
    for (const { derivedOperand, g } of collectVariantGroups(vv)) {
      // Sparse synth tables stay excluded.
      const factored = factorCompleteModifierGroup(g);
      if (factored) {
        for (const name of Object.values(factored.residual)) {
          if (!name) continue;
          for (const part of String(name).split('.'))
            touch(part, vv, 'bit-field', groupBitsLabel(g));
        }
        continue;
      }
      if (g.role === 'synth_head') continue;
      const kind = derivedOperand ? 'conditional pseudo-op' : 'bit-field';
      const bits = derivedOperand ? 'cond' : groupBitsLabel(g);
      for (const name of Object.values(g.values || {})) {
        if (!name) continue;
        for (const part of String(name).split('.')) { touch(part, vv, kind, bits); }
      }
    }
    for (const f of vv.flags || []) {
      const r = touch(f.name, vv, 'flag', String(f.bit),
                      flagCompatFor(vv.key, f.bit));
      if (r && Number.isInteger(f.semantic_owner_op)) { (r.owners || (r.owners = new Set())).add(f.semantic_owner_op); }
    }
    for (const c of vv.conditional_modifiers || []) { touch(c.token, vv, 'conditional pseudo-op', 'cond'); }
  }
  if (!byToken.size) {
    return '<div class="modifier-catalog"><div class="ml-caption">No modifier tokens declared for this opcode.</div></div>';
  }
  const rowsAll = [...byToken.values()].sort((a, b) => a.token.localeCompare(b.token));
  const usage = opcodeModifierUsage(op);
  const hideUnused = !!state.hideUnusedMods;
  // Warning rows survive the hide-unused filter: an unused selector bit must not be flipped blindly.
  const isWarned = r => r.compat.some(x =>
    x && (x.status === 'opcode-routing' || x.status === 'unmodeled-structural'));
  const rows = hideUnused ? rowsAll.filter(r => usage.get(r.token)?.any || isWarned(r)) : rowsAll;
  const hiddenN = rowsAll.length - rows.length;
  const mode = state.modCatMode ?? MOD_CAT_PREVIEW_ROWS;
  const shown = rows;
  const keyToIdx = new Map(op.variants.map((vv, i) => [vv.key, i + 1]));
  const observed = state.modNames?.[op.name] || null;
  const kindOrder = ['constant', 'bit-field', 'flag', 'conditional pseudo-op'];
  const html = shown.map(r => {
    const bits = [...r.bits].sort((a, b) => parseInt(a) - parseInt(b));
    const bitsTxt = bits.slice(0, 3).join(' · ') + (bits.length > 3 ? ` · +${bits.length - 3}` : '');
    const bitsTip = bits.length > 1 ? `Placement differs by variant: ${bits.join(' · ')}` :
        (bits[0] === 'always' ? 'Always printed; no encoding bit' :
         bits[0] === 'cond' ? 'Derived from an operand or field condition' : '');
    const missing = op.variants.filter(vv => !r.vkeys.has(vv.key)).map(vv => '#' + keyToIdx.get(vv.key));
    const covCls = r.vkeys.size === nVar ? 'all' : (r.vkeys.size >= nVar / 2 ? 'most' : 'few');
    const covTip = missing.length ? `Absent from ${missing.length} variant(s): ${missing.join(' ')}. Hover to dim them in the matrix above.`
      : '';
    const kinds = [...r.kinds].sort((a, b) => kindOrder.indexOf(a) - kindOrder.indexOf(b));
    const bad = r.compat.filter(x => x && (x.status === 'opcode-routing' || x.status === 'unmodeled-structural'));
    const badVariants = new Set(bad.map(x => x.vk)).size;
    const inconclusive = r.compat.filter(x => x?.status === 'inconclusive');
    const off = r.compat.find(x => x?.status === 'off');
    const flagDecls = op.variants.reduce((n, vv) =>
      n + (vv.flags || []).filter(f => f.name === r.token).length, 0);
    const pending = r.kinds.has('flag') && r.compat.length < flagDecls;
    const kindHtml = kinds.map(k => `<span class="ml-kind ml-kind-${k.replace(/\s+/g, '-')}">${escapeHtml(k)}</span>`).join('');
    // ->opN semantic owner plus the positive oracle verdict (every declaring variant probed).
    const ownerNote = r.owners && r.owners.size
      ? `<span class="ml-flag-owner" title="Printed in the dotted modifier chain, but semantically owned by operand ${[...r.owners].sort().join(', operand ')}">→op${[...r.owners].sort().join('·op')}</span>` : '';
    const okCompat = r.kinds.has('flag') && r.compat.length > 0 && !bad.length && !inconclusive.length && !off && !pending;
    const flagNote = bad.length
      ? `<div class="ml-flag-warning">⚠ ${escapeHtml([...new Set(bad.map(flagCompatSummary))].join(' · '))}<br>not a modifier on ${badVariants} variant${badVariants === 1 ? '' : 's'}</div>`
      : off ? `<div class="ml-flag-pending">${escapeHtml(off.note)}</div>`
      : inconclusive.length ? '<div class="ml-flag-pending">schema-declared; oracle check inconclusive</div>'
      : pending ? '<div class="ml-flag-pending">schema-declared; oracle check pending</div>'
      : okCompat ? '<div class="ml-flag-ok" title="Single-bit oracle probe on every declaring variant: setting the bit keeps the base opcode and operand shape, so it is a true modifier">✓ oracle-checked modifier</div>' : '';
    const count = Number(observed?.counts?.[r.token] || 0);
    const seenV = observed?.by_variant
      ? [...r.vkeys].filter(vk => Number(observed.by_variant[vk]?.counts?.[r.token] || 0) > 0).length : null;
    // modifier_names.json under-counts always-printed constants: credit the carrying variant's coverage,
    // but not for flag or bit-field carriers (their presence is value-dependent).
    let constSeen = 0;
    if (count === 0 && state.perVariantCov) {
      for (const vk of r.vkeys) {
        const vv = op.variants.find(v => v.key === vk);
        if (vv && variantSemanticConstants(vv).some(e => e.token === r.token))
          constSeen += Number(state.perVariantCov?.[vk]?.total || 0);
      }
    }
    // Never borrow another SM's counts.
    const att = state.attestObserved.get(`${state.arch}|${op.name}`) ?? null;
    const attCount = att?.available ? Number(att.tokenRows?.[r.token] || 0) : null;
    const cross = att?.cross || null;
    const localTokenComplete = tokenEvidenceComplete(att?.tokenEvidence) || tokenEvidenceComplete(state.modNames?._meta);
    const corpus = !observed ? (att == null
        ? '<span class="ml-corpus ml-corpus-na" title="Loading the native-corpus attestation record">…</span>'
        : !att.available ? '<span class="ml-corpus ml-corpus-na">corpus unavailable</span>' : attCount > 0
            ? `<span class="ml-corpus ml-corpus-safe" title="${attCount.toLocaleString()} native real-cubin rows carry this token (corpus_attest, ${escapeHtml(state.arch)})">● seen <b>${attCount.toLocaleString()}</b></span>`
            : mlRiskChipHtml(cross, r.token, state.arch, localTokenComplete)) : count > 0
        ? `<span class="ml-corpus ml-corpus-safe" title="${count.toLocaleString()} real-cubin hits${seenV != null ? ` across ${seenV} carrying variant${seenV === 1 ? '' : 's'}` : ''}">● seen <b>${count.toLocaleString()}</b></span>`
        : constSeen > 0
          ? `<span class="ml-corpus ml-corpus-safe" title="Always-printed constant: seen on ${constSeen.toLocaleString()} real-cubin rows of its carrying variant(s). modifier_names.json keeps no separate token count.">● seen <b>${constSeen.toLocaleString()}</b> <span class="ml-corpus-inferred">const</span></span>`
          : attCount > 0
            ? `<span class="ml-corpus ml-corpus-safe" title="${attCount.toLocaleString()} native real-cubin rows carry this token (corpus_attest, ${escapeHtml(state.arch)}; modifier_names keeps no token count here)">● seen <b>${attCount.toLocaleString()}</b></span>`
            : mlRiskChipHtml(cross, r.token, state.arch, localTokenComplete);
    return `<tr class="ml-row" data-vkeys="${escapeHtml(JSON.stringify([...r.vkeys]))}">
      <td class="ml-token"><button type="button" class="ml-combo-add" data-tok="${escapeHtml(r.token)}" title="Add .${escapeHtml(r.token)} to the Modifier Combination tray below, to ask which variants can emit it with the others">＋</button><span class="ml-token-dot">.</span>${escapeHtml(r.token)}</td>
      <td class="ml-kind-cell">${kindHtml}${ownerNote}${flagNote}</td>
      <td class="ml-bits"${bitsTip ? ` title="${escapeHtml(bitsTip)}"` : ''}>${escapeHtml(bitsTxt)}${bits.length > 1 ? ' <span class="ml-varies">varies</span>' : ''}</td>
      <td class="ml-cov ml-cov-${covCls}"${covTip ? ` title="${escapeHtml(covTip)}"` : ''}>${r.vkeys.size}/${nVar}</td>
      <td>${corpus}</td>
    </tr>`;
  }).join('');
  const muToggle = `<label class="mu-toggle-label" title="Hide modifiers that no corpus evidence shows in any variant of this opcode. Joined by token name, so the same modifier at another bit position in a sibling variant counts as used. Also filters the value tables below."><input type="checkbox" class="mu-toggle"${hideUnused ? ' checked' : ''}> hide corpus-unused${hiddenN ? `<span class="mu-hidden-note"> · ${hiddenN} token${hiddenN === 1 ? '' : 's'} hidden</span>` : ''}</label>`;
  return `<div class="modifier-catalog">
    <div class="ml-head"><span class="ml-count">${rows.length} modifier${rows.length === 1 ? '' : 's'}</span>${muToggle}
      ${rows.length > MOD_CAT_PREVIEW_ROWS ? `<button type="button" class="catalog-expand" data-catalog="modifiers" aria-expanded="${mode === 'all'}">${mode === 'all' ? 'Use scroll window' : 'Expand all rows'}</button>` : ''}</div>
    <div class="mod-cat-scroll" data-rows="${mode === 'all' ? 'all' : String(MOD_CAT_PREVIEW_ROWS)}"><table class="mod-landscape">
      <thead><tr><th>token</th><th>kind</th><th>bit window</th><th>variants</th><th>corpus use</th></tr></thead>
      <tbody>${html}</tbody>
    </table></div>
  </div>`;
}

// Only while still on the same (arch, opcode), and never while the reader types in a detail field unless
// `force` (a rebuild destroys focus). Returns the live op or null.
function refreshModifierCatalog(arch, opName, force) {
  if ((state.arch || state.archPrimary) !== arch || state.selectedOp !== opName) return null;
  if (!force) {
    const active = document.activeElement;
    if (active && document.getElementById('detailInner')?.contains(active) &&
        ['INPUT', 'SELECT', 'TEXTAREA'].includes(active.tagName)) return null;
  }
  const liveOp = state.opList.find(x => x.name === opName);
  const cat = document.querySelector('[data-modifier-catalog]');
  if (cat && liveOp) {
    const prevScroll = cat.querySelector?.('.mod-cat-scroll');
    const st = prevScroll ? prevScroll.scrollTop : 0;
    const sl = prevScroll ? prevScroll.scrollLeft : 0;
    cat.innerHTML = renderModifierLandscape(liveOp);
    const nextScroll = cat.querySelector?.('.mod-cat-scroll');
    if (nextScroll && (st || sl)) { nextScroll.scrollTop = st; nextScroll.scrollLeft = sl; }
    sizeRowWindow(nextScroll);
    bindModifierLandscapeHover(document.getElementById('detailInner'));
  }
  return liveOp || null;
}

// Arch not pinned, so per_arch covers every SM: browsed counts land in tokenRows, siblings in `cross`.
function ensureAttestObserved(op) {
  if (!archCapability('attestation')) { return Promise.resolve(null); }
  const arch = state.arch;
  const key = `${arch}|${op.name}`;
  if (state.attestObserved.has(key)) return Promise.resolve(null);
  const inflight = state.attestLoading.get(key);
  if (inflight) return inflight;
  const p = lifecycle.fetch(`/api/attest?mnemonic=${encodeURIComponent(op.name)}` +
        `&per_token=1`, { priority: 'low' }) .then(lifecycle.guard(r => r.json())).then(lifecycle.guard(d => {
      const e = d?.per_arch?.[arch];
      // Archs with no artifact stay out of `archs`.
      const cross = { tokenRows: {}, archs: [], completeArchs: [] };
      for (const [a, ent] of Object.entries(d?.per_arch || {})) {
        if (!ent || ent.available === false || !ent.in_schema) continue;
        cross.archs.push(a);
        if (tokenEvidenceComplete(ent.token_evidence)) cross.completeArchs.push(a);
        for (const [tok, n] of Object.entries(ent.token_rows || {})) {
          if (!(n > 0)) continue;
          (cross.tokenRows[tok] || (cross.tokenRows[tok] = {}))[a] = n;
        }
      }
      state.attestObserved.set(key, {
        available: !!(d?.ok && d?.available !== false && e &&
                      e.available !== false && e.in_schema),
        rows: e?.rows || 0,
        tokenRows: e?.token_rows || {},
        tokenVks: e?.token_vks || {},
        tokenEvidence: e?.token_evidence || null,
        cross,
      });
    })).catch(lifecycle.guard(() => {
      state.attestObserved.set(key, { available: false });
    })).finally(lifecycle.guard(() => {
      state.attestLoading.delete(key);
      const liveOp = refreshModifierCatalog(arch, op.name);
      // The native token evidence also feeds the per-value usage marks.
      if (liveOp) {
        const liveV = liveOp.variants.find(x => x.key === state.selectedVariant) || liveOp.variants[0];
        const slot = document.querySelector('[data-modifier-groups]');
        if (slot && liveV) {
          slot.innerHTML = renderModifierGroups(liveOp, liveV);
          decorateAttestModifiers();
        }
      }
    }));
  state.attestLoading.set(key, p);
  return p;
}

function ensureFlagCompat(op) {
  const pairs = [];
  const seen = new Set();
  for (const v of op.variants) for (const f of v.flags || []) {
    const key = flagCompatKey(v.key, f.bit);
    if (!state.flagCompat.has(key) && !seen.has(key)) {
      pairs.push({ vk: v.key, bit: f.bit });
      seen.add(key);
    }
  }
  if (!pairs.length) return;
  const arch = state.arch || state.archPrimary;
  const loadKey = `${arch}|${op.name}`;
  if (state.flagCompatLoading.has(loadKey)) return;
  const p = postJson('/api/flag_compat', { pairs, ...archBody() }).then(lifecycle.guard(d => {
    // A shared studio keeps nvdisasm off: no check ran, and each flag says so in its sentence.
    if (offSentence(d)) {
      for (const pair of pairs) state.flagCompat.set(`${arch}|${pair.vk}|${pair.bit}`, { ...pair, status: 'off', note: offSentence(d) });
      return;
    }
    if (!d.ok) throw new Error(d.error || 'flag compatibility request failed');
    for (const rec of d.results || []) {
      if (rec.vk && Number.isInteger(rec.bit)) { state.flagCompat.set(`${arch}|${rec.vk}|${rec.bit}`, rec); }
    }
  })).catch(lifecycle.guard(e => {
    for (const pair of pairs) {
      state.flagCompat.set(`${arch}|${pair.vk}|${pair.bit}`, { ...pair, status: 'inconclusive', error: e.message, });
    }
  })).finally(lifecycle.guard(() => {
    state.flagCompatLoading.delete(loadKey);
    if (!refreshModifierCatalog(arch, op.name)) return;
    document.getElementById('detailBitlayout')?._refreshFlagCompat?.();
  }));
  state.flagCompatLoading.set(loadKey, p);
}

// Conditional tokens appear only when an operand takes a sentinel (IMAD prints .MOV when a source is -1).
function formatConditionalClause(w) {
  if (!w || typeof w !== 'object') return '?';
  const cmp = (lhs) => {
    if (Object.prototype.hasOwnProperty.call(w, 'equals')) return `${lhs} == ${w.equals}`;
    if (Object.prototype.hasOwnProperty.call(w, 'not_equals')) return `${lhs} != ${w.not_equals}`;
    if (Array.isArray(w.value_in)) {
      const vals = w.value_in;
      const shown = vals.length <= 8 ? vals.join(', ') : `${vals.slice(0, 6).join(', ')}, … (${vals.length} values)`;
      return `${lhs} in {${shown}}`;
    }
    return lhs;
  };
  if (Number.isInteger(w.op_index)) return cmp(`operand[${w.op_index}]`);
  if (Array.isArray(w.field) && w.field.length >= 2) {
    const [st, ln] = w.field;
    return cmp(`bits[${st}..${st + ln - 1}]`);
  }
  if (Number.isInteger(w.bit)) {
    const val = Object.prototype.hasOwnProperty.call(w, 'bit_equals') ? w.bit_equals
              : Object.prototype.hasOwnProperty.call(w, 'equals') ? w.equals : '?';
    return `bit[${w.bit}] == ${val}`;
  }
  return '?';
}

function renderModifierSurface(op, v) {
  const rows = [];
  // Presence, not length: an empty per-variant order is the gen1 seal. Falling back to the opcode-wide
  // table would advertise an order the decoder refuses.
  const perVariant = Array.isArray(v.modifier_order);
  const order = perVariant ? v.modifier_order : state.modOrder?.[op.name];
  if (order && order.length) {
    const SHOW = 24;
    const chip = t => `<span class="mo-chip${isPlaceholderToken(t) ? ' tok-rsv' : ''}">.${escapeHtml(t)}</span>`;
    const head = order.slice(0, SHOW).map(chip).join('');
    const tail = order.length > SHOW
      ? `<details class="mo-tail"><summary>+${(order.length - SHOW).toLocaleString()} more</summary><div class="mo-strip">${order.slice(SHOW).map(chip).join('')}</div></details>`
      : '';
    rows.push(`<div class="msf-row">
      <span class="msf-k" title="The canonical order in which nvdisasm prints the modifier tokens. Not a value table.">token order<span class="msf-scope">${perVariant ? 'this variant' : 'opcode-wide'}</span></span>
      <div class="mo-strip"><span class="mo-chip mo-mnem">${escapeHtml(op.name)}</span>${head}${tail}</div>
    </div>`);
  }
  const cm = variantSemanticConstants(v);
  if (cm.length) {
    rows.push(`<div class="msf-row">
      <span class="msf-k" title="Tokens this variant always prints: declared directly, or factored from every legal aggregate-head value">constant</span>
      <div class="mo-strip">${cm.map(e => `<span class="mo-chip mo-const" title="${escapeHtml(e.source !== 'schema'
        ? `Printed in all ${e.nVals} encoded values of ${e.role} at bits ${e.bits}. Factored for display only; the decoder table is unchanged.`
        : 'Not encoded in a bit field')}">.${escapeHtml(e.token)}</span>`).join('')}</div>
    </div>`);
  }
  const cnd = Array.isArray(v.conditional_modifiers) ? v.conditional_modifiers : [];
  if (cnd.length) {
    const conds = cnd.map(c => {
      const when = (c.when || []).map(formatConditionalClause).join(' and ');
      const operandDerived = (c.when || []).some(w => Number.isInteger(w.op_index) || Array.isArray(w.field));
      return `<div class="msf-cond">
        <span class="mo-chip mo-cond">.${escapeHtml(c.token || '?')}</span>
        <span class="msf-cond-when">printed when ${escapeHtml(when || '?')}</span>
        ${operandDerived ? '<span class="msf-pseudo">operand-derived pseudo-op form · not independently combinable</span>' : ''}
        ${c.role ? `<span class="msf-cond-role" title="Learner that derived this rule">${escapeHtml(c.role)}</span>` : ''}
      </div>`;
    }).join('');
    rows.push(`<div class="msf-row">
      <span class="msf-k">conditional</span>
      <div class="msf-conds">${conds}
        ${cnd.length > 1 ? '<div class="msf-overlap-note">⚠ The schema models these as overlapping rules with no precedence; the live nvdisasm decode above is authoritative.</div>' : ''}
      </div>
    </div>`);
  }
  if (!rows.length && !collectVariantGroups(v).length) return '';
  rows.push(`<div class="msf-legend"><span class="msf-legend-k">legend</span>
    <span class="mo-chip mo-eg">.TOKEN</span> real ISA token ·
    <span class="mn empty msf-eg-empty">ø</span> plain form (no token printed) ·
    <span class="mo-chip tok-rsv mo-eg">.???0</span> reserved / underived — not a real token ·
    <span class="rsv-badge">part reserved</span> compound value carrying one
  </div>`);
  return `<div class="mod-surface">${rows.join('')}</div>`;
}

// Value tables bucket rows as real / part (carries a reserved part) / full (collapsed). Buckets above
// MG_INLINE go behind a lazy <details> capped at MG_CAP: a giant table once locked the page.
const MG_INLINE = 32;
const MG_PREVIEW = 24;
const MG_CAP = 300;
let _mgSeq = 0;
const _mgData = new Map(); // mgId → {real, part, full} of [val, name, kind, usage] rows

function mgRow(val, name, kind, withBadge = true, usage = null) {
  const vTitle = Number(val) >= 10 ? ` title="0x${Number(val).toString(16)}"` : '';
  if (kind === 'empty') {
    return `<div class="mv mv-default"${vTitle}>${val}</div>` +
      `<div class="mn empty">ø<span class="mg-plain-badge">plain form</span></div>`;
  }
  if (kind === 'full') { return `<div class="mv rsv"${vTitle}>${val}</div><div class="mn rsv">${escapeHtml(name)}</div>`; }
  const parts = String(name).split('.');
  const tok = parts.length > 1 ? parts.map(p => `<span class="tok${isPlaceholderToken(p) ? ' tok-rsv' : ''}">${escapeHtml(p)}</span>`)
        .join('<span class="tok-dot">.</span>') : escapeHtml(name);
  const badge = (kind === 'part' && withBadge)
    ? ' <span class="rsv-badge">part reserved</span>' : '';
  const mark = usage == null ? '' : usageMarkHtml(usage);
  return `<div class="mv"${vTitle}>${val}</div><div class="mn${kind === 'part' ? ' rsv-part' : ''}" data-token="${escapeHtml(String(name))}">${tok}${mark}${badge}</div>`;
}

function mgGridHtml(rows, cap, withBadge = true) {
  const shown = rows.slice(0, cap);
  let html = `<div class="modifier-table">${shown.map(([v, n, k, u]) => mgRow(v, n, k, withBadge, u)).join('')}</div>`;
  if (rows.length > shown.length) {
    html += `<div class="mg-capnote">showing ${shown.length} of ${rows.length.toLocaleString()} — use the filter box to narrow</div>`;
  }
  return html;
}

function renderModifierGroups(op, v) {
  _mgData.clear();
  _mgSeq = 0;
  const usage = opcodeModifierUsage(op);
  const hideUnused = !!state.hideUnusedMods;
  const groups = (v.modifier_groups || []).map(g => {
    const o = operandContainingGroup(v, g);
    return o ? { ...g, _derivedOperand: o.index } : g;
  });
  const opMods = [];
  for (const o of (v.operands || [])) {
    if (o.modifier_group) opMods.push({ ...o.modifier_group, _operand: o.index });
    for (const eg of (o.extra_modifier_groups || [])) { opMods.push({ ...eg, _operand: o.index, _extra: true }); }
  }
  const all = groups.concat(opMods);
  if (!all.length) return '<div class="row"><span class="v" style="color: var(--fg-2)">No modifier groups.</span></div>';
  const overlapNames = groupOverlapNames(all);
  return all.map((g, gi) => {
    const mgId = 'mg' + (_mgSeq++);
    const owner = g._operand != null ? `operand[${g._operand}]${g._extra ? ' · post-modifier' : ''}`
      : g._derivedOperand != null ? `derived from operand[${g._derivedOperand}] sentinel` : 'top-level';
    const printsOn = (g._operand == null && Number.isInteger(g.semantic_owner_op))
      ? `<span class="mg-owner-op" title="The token belongs to operand ${g.semantic_owner_op}; nvdisasm prints it in the opcode's dotted chain">→ op${g.semantic_owner_op}</span>` : '';
    let bitsLabel;
    if (typeof g.start === 'number' && typeof g.len === 'number') {
      bitsLabel = `bits ${formatBitWindows([[g.start, g.len]])} (${g.len} bit${g.len === 1 ? '' : 's'})`;
    } else if (Array.isArray(g.bits) && g.bits.length) {
      // Compound bit-field: HFMA2 packs five bits whose combined value indexes the values table.
      const totalLen = g.bits.reduce((acc, [_, ln]) => acc + ln, 0);
      bitsLabel = `bits {${formatBitWindows(g.bits)}} (${totalLen} bits)`;
    } else { bitsLabel = '(no bit window)'; }
    const real = [], part = [], full = [];
    let hiddenUnused = 0;
    for (const [val, name] of Object.entries(g.values || {})) {
      if (name === '' || name == null) { real.unshift([val, name, 'empty', null]); continue; }
      const k = placeholderKind(name);
      const u = k === 'full' ? null : modifierUsageKind(usage, name, v.key);
      if (hideUnused && !u) { hiddenUnused++; continue; }
      if (k === 'full') full.push([val, name, 'full', null]);
      else if (k === 'part') part.push([val, name, 'part', u]);
      else real.push([val, name, '', u]);
    }
    const total = real.length + part.length + full.length;
    _mgData.set(mgId, { real, part, full });
    const badges = [];
    if (Array.isArray(g.bits) && g.bits.length > 1) {
      badges.push(`<span class="mg-badge" title="${g.bits.length} disjoint bit windows packed into one value table (segment[0] = LSB)">compound ×${g.bits.length}</span>`);
    }
    if (g.faithful) {
      badges.push(`<span class="mg-badge mg-badge-faith" title="The value table is verbatim nvdisasm output for every index, learned exhaustively">faithful</span>`);
    }
    if (g._derivedOperand != null) {
      badges.push(`<span class="mg-badge mg-badge-derived" title="This window is physically the operand field. Its named sentinel selects a pseudo-op form.">operand sentinel · not an independent field</span>`);
    }
    if (overlapNames[gi].length) {
      const others = overlapNames[gi].join(', ');
      badges.push(`<span class="mg-badge mg-badge-overlap" title="The two selectors are not independent: the bit editor context-gates the dependent dropdown.">overlaps ${escapeHtml(others)} — table indexed jointly over shared bits</span>`);
    }
    const counts = [`${real.length.toLocaleString()} value${real.length === 1 ? '' : 's'}`];
    if (part.length) counts.push(`${part.length.toLocaleString()} partial`);
    if (full.length) counts.push(`${full.length.toLocaleString()} reserved`);
    if (hiddenUnused) counts.push(
      `<span class="mu-hidden-note" title="Hidden by the &quot;hide corpus-unused&quot; toggle in the modifier catalog above">${hiddenUnused.toLocaleString()} corpus-unused hidden</span>`);
    // Must match mgGridHtml's slice, or its "showing X of Y" note can never fire.
    let body = mgGridHtml(real, real.length <= MG_INLINE ? MG_INLINE : MG_PREVIEW);
    if (real.length > MG_INLINE) {
      body += `<details class="mg-more" data-mg="${mgId}" data-bucket="real"><summary>show all ${real.length.toLocaleString()} values</summary><div class="mg-more-body"></div></details>`;
    }
    if (part.length && part.length <= 12) {
      body += mgGridHtml(part, 12);
    } else if (part.length) {
      body += `<details class="mg-more mod-rsv" data-mg="${mgId}" data-bucket="part"><summary>${part.length.toLocaleString()} partially-derived value${part.length === 1 ? '' : 's'} (compound values carrying a reserved/??? part)</summary><div class="mg-more-body"></div></details>`;
    }
    if (full.length) {
      body += `<details class="mg-more mod-rsv" data-mg="${mgId}" data-bucket="full"><summary>${full.length.toLocaleString()} reserved / underived value${full.length === 1 ? '' : 's'} (INVALID/UNKNOWN/??? — not real ISA tokens)</summary><div class="mg-more-body"></div></details>`;
    }
    const filterBox = total > 48
      ? `<input class="mg-filter" type="search" data-mg="${mgId}" placeholder="⌕ filter ${total.toLocaleString()} values… (token substring)" spellcheck="false" autocomplete="off">`
      : '';
    return `<div class="mg-card">
      <div class="mg-head">
        <span class="mg-role" title="Learned group role">${escapeHtml(g.role || (g.id != null ? 'group ' + g.id : 'modifiers'))}</span>
        ${printsOn}
        <span class="mg-where">${owner}</span>
        <span class="mg-bits">${bitsLabel}</span>
        ${badges.join('')}
        <span class="mg-counts">${counts.join(' · ')}</span>
      </div>
      ${filterBox}
      <div class="mg-static">${body}</div>
      <div class="mg-filtered" hidden></div>
    </div>`;
  }).join('');
}

// 'toggle' does not bubble, so it is captured.
let _mgBound = false;
function bindModifierGroupsOnce() {
  const host = document.getElementById('detailInner');
  if (!host || _mgBound) return;
  _mgBound = true;
  lifecycle.listen(host, 'toggle', (e) => {
    const det = e.target;
    if (!det.classList?.contains('mg-more') || !det.open || det.dataset.rendered) return;
    const d = _mgData.get(det.dataset.mg);
    const body = det.querySelector('.mg-more-body');
    if (!d || !body) return;
    body.innerHTML = mgGridHtml(d[det.dataset.bucket] || [], MG_CAP, det.dataset.bucket !== 'part');
    det.dataset.rendered = '1';
    decorateAttestModifiers();
  }, true);
  // A full detail re-render from state, so every surface and the hash stay in sync.
  lifecycle.listen(host, 'change', (e) => {
    if (!e.target.closest?.('.mu-toggle')) return;
    state.hideUnusedMods = !!e.target.checked;
    renderDetail();
    pushNav();
  });
  lifecycle.listen(host, 'input', (e) => {
    const inp = e.target.closest?.('.mg-filter');
    if (!inp) return;
    const d = _mgData.get(inp.dataset.mg);
    const card = inp.closest('.mg-card');
    if (!d || !card) return;
    const stat = card.querySelector('.mg-static');
    const fl = card.querySelector('.mg-filtered');
    const q = inp.value.trim().toLowerCase();
    if (!q) {
      if (stat) stat.hidden = false;
      if (fl) { fl.hidden = true; fl.innerHTML = ''; }
      return;
    }
    const hay = [...d.real, ...d.part, ...d.full];
    const hits = hay.filter(([, n]) => String(n == null ? 'ø' : n).toLowerCase().includes(q));
    fl.innerHTML = `<div class="mg-hitcount">${hits.length.toLocaleString()} of ${hay.length.toLocaleString()} match</div>` + mgGridHtml(hits, MG_CAP);
    stat.hidden = true;
    fl.hidden = false;
    decorateAttestModifiers();
  });
}

// The variant's sample as HTML: registers renumbered by operand position, the synthesized @P0 stripped,
// and each reserved or underived modifier marked as a placeholder, never a token to try.
function colorizedSample(v) {
  if (!v?.sample_disasm) return '';
  const s = stripSassGuard(v.sample_disasm).replace(/;$/, '');
  const head = s.split(' ', 1)[0];
  const headHtml = head.split('.').map((t, i) => (i > 0 && isPlaceholderToken(t)
    ? `<span class="tok-rsv" title="A reserved or underived placeholder, not a real ISA token">${escapeHtml(t)}</span>`
    : escapeHtml(t))).join('.');
  const tail = s.slice(head.length).trim();
  if (!tail) return headHtml;
  const ops = [];
  let depth = 0, cur = '';
  for (const c of tail) {
    if (c === '[' || c === '(') depth++;
    else if (c === ']' || c === ')') depth = Math.max(0, depth - 1);
    if (c === ',' && depth === 0) { ops.push(cur.trim()); cur = ''; }
    else cur += c;
  }
  if (cur.trim()) ops.push(cur.trim());
  const renumbered = ops.map((tok, idx) => {
    let out = tok.replace(SASS_REG_KIND_RE, (_, k) => `${k}${idx}`);
    // The canonical sample has all immediates at zero.
    out = out.replace(/(^|[\s,(\[+-])(0|0x0|0\.0|-0x0)(?=$|[\s,)\]+])/g,
                      (_, pre) => `${pre}0x${idx.toString(16)}`);
    return escapeHtml(out);
  });
  return `${headHtml} ${renumbered.join(', ')}`;
}

function renderDescription(opName) {
  const d = state.descriptions?.[opName];
  if (!d) return '';
  return `<span class="op-desc-inline">${d}</span>`;
}

export { bindCollapsibles, bindModifierGroupsOnce, bindModifierLandscapeHover, bindVariantMatrix,
  buildModifierUsage, collectVariantGroups, colorizedSample, derivedSentinelsForOperand,
  ensureAttestObserved, ensureFlagCompat, factorCompleteModifierGroup, flagCompatFor, flagCompatSummary,
  groupBitsLabel, operandContainingGroup, renderDescription, renderMergedKeys, renderModifierGroups,
  renderModifierLandscape, renderModifierSurface, renderVariantMatrix, restoreMatrixState, usageMarkHtml,
  variantSemanticConstants };
