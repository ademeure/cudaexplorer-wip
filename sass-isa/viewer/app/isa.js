// ISA search: the opcode and modifier-token index, its ranking and results.
import { archCapability, escapeHtml, isPlaceholderToken, lifecycle, state } from './core.js';
import { buildOpHash, opLinkTarget, openOpDrawer, openOpHere, replaceNav, safeDecodeHash, switchView } from './nav.js';
import { displayArch, selectOp } from './arch.js';
import { isOpcodeHexQuery, renderDetail, variantOpcodeHexTokens } from './detail.js';
import { attestArchIndex, attestAvailable, attestMatrixRow, variantAttestPass } from './evidence.js';
import { buildModifierUsage, collectVariantGroups, ensureAttestObserved, factorCompleteModifierGroup,
  groupBitsLabel, usageMarkHtml, variantSemanticConstants } from './modifiers.js';
import { searchHashPart } from './corpus.js';
import { updateIsaComboBand } from './modcombo.js';

// ISA search: opcode mnemonics, printed modifier tokens (compounds split, placeholders excluded) and
// variant keys, over a per-arch memoized index. A token badge claims "corpus-used" on token evidence only;
// attest pills on carriers are labelled as carrier attestation.
const ISA_CAPS = { ops: 30, tokens: 40, vkeys: 40, carrierOps: 12, carrierVks: 16 };
const ISA_KIND_ORDER = ['constant', 'bit-field', 'flag', 'conditional pseudo-op'];
const ISA_KIND_LABEL = {
  'constant': 'always-printed constant (no encoding choice on its carrying variants)',
  'bit-field': 'a value of an encoded modifier bit-field',
  'flag': 'a single-bit flag',
  'conditional pseudo-op': 'printed when an operand/field condition holds',
};

// modifier_names first, then native corpus_attest rows; constant inference from carrier coverage only when
// neither has a positive count. {n, src}, or null when no artifact answers.
function isaTokenOpCount(opName, token, constVks) {
  const cov = state.perVariantCov || null;
  let constSeen = 0;
  if (cov) for (const vk of constVks || []) constSeen += Number(cov[vk]?.total || 0);
  const observed = state.modNames?.[opName] || null;
  if (observed) {
    const n = Number(observed.counts?.[token] || 0);
    if (n > 0) return { n, src: 'tok' };
    if (constSeen > 0) return { n: constSeen, src: 'const' };
    return { n: 0, src: 'tok' };
  }
  const att = state.attestObserved.get(`${state.arch}|${opName}`);
  if (att?.available) {
    const n = Number(att.tokenRows?.[token] || 0);
    if (n > 0) return { n, src: 'att' };
    if (constSeen > 0) return { n: constSeen, src: 'const' };
    return { n: 0, src: 'att' };
  }
  if (constSeen > 0) return { n: constSeen, src: 'const' };
  return null;
}

// 'this' (browsed SM), 'other' (only elsewhere), 'oracle' (covered, emitted nowhere), 'none'. Null slots never count.
function isaAttestAgg(vks) {
  const m = state.attestMatrix;
  const out = { verdict: 'none', thisRows: 0, otherArchs: [], totalRows: 0 };
  if (!m) return out;
  const archIdx = attestArchIndex(state.arch);
  let covered = false;
  const others = new Set();
  for (const vk of vks || []) {
    const row = attestMatrixRow(vk);
    if (!Array.isArray(row)) continue;
    row.forEach((n, i) => {
      if (n == null) return;
      covered = true;
      if (n > 0) {
        out.totalRows += n;
        if (i === archIdx) out.thisRows += n;
        else others.add(m.archs[i]);
      }
    });
  }
  out.otherArchs = [...others];
  out.verdict = out.thisRows > 0 ? 'this' : others.size ? 'other' : covered ? 'oracle' : 'none';
  return out;
}

// Variant attestation proves the variant was emitted, never one token.
function isaAttestPill(agg, what) {
  if (!attestAvailable() || !agg) return '';
  const a = displayArch(state.arch);
  if (agg.verdict === 'this') {
    const also = agg.otherArchs.length ? ` It also appears on ${agg.otherArchs.map(displayArch).join(', ')}.` : '';
    return `<span class="mx-att this-sm" title="The historical sample contains ${agg.thisRows.toLocaleString()} observations of ${escapeHtml(what)} on ${escapeHtml(a)}.${escapeHtml(also)}">${escapeHtml(state.arch)} ✓</span>`;
  }
  if (agg.verdict === 'other') {
    return `<span class="mx-att other-sm" title="The historical sample includes ${escapeHtml(what)} only on ${escapeHtml(agg.otherArchs.map(displayArch).join(', '))}. It contains no examples on ${escapeHtml(a)}.">other SM${agg.otherArchs.length === 1 ? '' : 's'} (${agg.otherArchs.length})</span>`;
  }
  if (agg.verdict === 'oracle') {
    return `<span class="mx-att oracle" title="nvdisasm accepts ${escapeHtml(what)}. It was absent from the historical sample.">oracle-only</span>`;
  }
  return `<span class="mx-att none" title="No corpus-attestation artifact covers ${escapeHtml(what)}: real-compiler use is unknown, not disproven.">—</span>`;
}

// Carrier entries keep vk->ins_key so chips print the ins_key while deep links use the dict key.
function buildIsaIndex() {
  const cov = state.perVariantCov || null;
  const ops = [], vkeys = [];
  const tokMap = new Map();
  for (const op of (state.opList || [])) {
    const usage = buildModifierUsage(op, {
      observed: state.modNames?.[op.name] || null,
      att: state.attestObserved.get(`${state.arch}|${op.name}`) || null,
      cov,
    });
    let covTotal = 0;
    const vksAll = [];
    for (const v of op.variants) {
      vksAll.push(v.key);
      const c = Number(cov?.[v.key]?.total || 0);
      covTotal += c;
      vkeys.push({ vk: v.key, ik: v.ins_key || v.key, op: op.name,
                   category: op.category || '',
                   lower: String(v.ins_key || v.key).toLowerCase(),
                   vkLower: String(v.key).toLowerCase(),
                   hexLower: variantOpcodeHexTokens(v).join(' '),
                   cov: c });
    }
    const desc = String(state.descriptions?.[op.name] || '');
    ops.push({ name: op.name, lower: op.name.toLowerCase(),
               desc, descLower: desc.toLowerCase(),
               category: op.category || '', nVars: op.variants.length,
               covTotal, attest: isaAttestAgg(vksAll), op });
    const touched = new Set();
    const touch = (raw, v, kind, role, bitsLabel) => {
      for (const part of String(raw || '').split('.')) {
        if (!part || isPlaceholderToken(part)) continue;
        let t = tokMap.get(part);
        if (!t) {
          tokMap.set(part, t = { token: part, lower: part.toLowerCase(),
                                 kinds: new Set(), roles: new Set(),
                                 ops: new Map() });
        }
        t.kinds.add(kind);
        if (role) t.roles.add(role);
        let o = t.ops.get(op.name);
        if (!o) {
          t.ops.set(op.name, o = { op, name: op.name, vks: new Map(),
                                   constVks: new Set(), kinds: new Set(),
                                   roles: new Set(), bits: new Set() });
        }
        o.vks.set(v.key, v.ins_key || v.key);
        o.kinds.add(kind);
        if (role) o.roles.add(role);
        if (bitsLabel) o.bits.add(bitsLabel);
        if (kind === 'constant') o.constVks.add(v.key);
        touched.add(part);
      }
    };
    for (const v of op.variants) {
      for (const e of variantSemanticConstants(v))
        touch(e.token, v, 'constant', null, e.source !== 'schema'
          ? (String(e.bits || '').length ? `always (factored from ${e.bits})` : 'always (constant modifier — no bits)') : 'always');
      for (const { derivedOperand, g } of collectVariantGroups(v)) {
        const factored = factorCompleteModifierGroup(g);
        if (factored) {
          for (const name of Object.values(factored.residual)) {
            if (name) touch(name, v, 'bit-field', g.role || null,
                            groupBitsLabel(g));
          }
          continue;
        }
        if (g.role === 'synth_head') continue;
        const kind = derivedOperand ? 'conditional pseudo-op' : 'bit-field';
        const bits = derivedOperand ? 'cond' : groupBitsLabel(g);
        for (const name of Object.values(g.values || {})) { if (name) touch(name, v, kind, g.role || null, bits); }
      }
      for (const f of v.flags || []) touch(f.name, v, 'flag', null, String(f.bit));
      for (const c of v.conditional_modifiers || []) { touch(c.token, v, 'conditional pseudo-op', null, 'cond'); }
    }
    for (const tok of touched) {
      const o = tokMap.get(tok).ops.get(op.name);
      const r = usage.get(tok);
      o.used = !!(r && r.any);
      o.usedVks = r ? r.vks : new Set();
      o.count = isaTokenOpCount(op.name, tok, o.constVks);
      o.attest = isaAttestAgg([...o.vks.keys()]);
    }
  }
  const tokens = [...tokMap.values()];
  for (const t of tokens) { t.rolesLower = [...t.roles].map(r => r.toLowerCase()); }
  return { ops, tokens, vkeys };
}

// attestObserved only grows, so its size is a sound memo key.
let _isaIndexCache = { key: null, index: null };
function isaIndex() {
  const key = [state.arch, (state.opList || []).length,
               state.modNames ? 1 : 0, state.perVariantCov ? 1 : 0,
               state.attestMatrix ? 1 : 0, state.attestObserved.size].join('|');
  if (_isaIndexCache.key === key) return _isaIndexCache.index;
  const index = buildIsaIndex();
  _isaIndexCache = { key, index };
  return index;
}

// Whitespace-separated terms, ANDed. Ranks: 0 exact, 1 prefix, 2 at a './_' boundary, 3 substring, -1 none.
function isaParseQuery(q) { return String(q || '').trim().toLowerCase().split(/\s+/) .map(t => t.replace(/^\.+/, '')).filter(Boolean); }

function isaMatchRank(term, lower) {
  if (!term || !lower) return -1;
  const i = lower.indexOf(term);
  if (i < 0) return -1;
  if (i === 0) return lower.length === term.length ? 0 : 1;
  const prev = lower[i - 1];
  return (prev === '.' || prev === '_') ? 2 : 3;
}

// Every term must match somewhere. Once a term hits a token the rest may name a carrier, but a bare opcode
// query never floods variant keys. `total` counts matches, `filtered` what the filters hid.
function isaSearchIndex(index, q, filters) {
  const terms = isaParseQuery(q);
  const out = { terms,
                ops: { items: [], total: 0, filtered: 0 },
                tokens: { items: [], total: 0, filtered: 0 },
                vkeys: { items: [], total: 0, filtered: 0 } };
  if (!terms.length) return out;
  const f = filters || {};
  const attestMode = f.attest || 'all';
  const archIdx = attestArchIndex(state.arch);
  const passAttest = agg => attestMode === 'this' ? agg.verdict === 'this'
    : attestMode === 'any' ? (agg.verdict === 'this' || agg.verdict === 'other') : true;
  const passCat = category => !f.cat || category === f.cat;

  for (const o of index.ops) {
    let rank = 0, ok = true, nameHit = false;
    for (const t of terms) {
      const rn = isaMatchRank(t, o.lower);
      const rd = o.descLower ? isaMatchRank(t, o.descLower) : -1;
      if (rn < 0 && rd < 0) { ok = false; break; }
      if (rn >= 0) nameHit = true;
      rank += rn >= 0 ? rn : rd + 4;
    }
    if (!ok) continue;
    out.ops.total++;
    if (!passCat(o.category) || !passAttest(o.attest) || (f.usedOnly && !(o.covTotal > 0 || o.attest.totalRows > 0))) {
      out.ops.filtered++;
      continue;
    }
    out.ops.items.push({ ...o, rank, nameHit });
  }
  out.ops.items.sort((a, b) => a.rank - b.rank || b.covTotal - a.covTotal || a.name.localeCompare(b.name));

  for (const t of index.tokens) {
    let rank = 0, ok = true, roleHit = false, direct = false;
    const carrierTerms = [];
    for (const term of terms) {
      const rt = isaMatchRank(term, t.lower);
      let rr = -1;
      for (const rl of t.rolesLower) {
        const r = isaMatchRank(term, rl);
        if (r >= 0 && (rr < 0 || r < rr)) rr = r;
      }
      if (rt >= 0 || rr >= 0) {
        direct = true;
        if (rt < 0) roleHit = true;
        rank += rt >= 0 ? (rr >= 0 ? Math.min(rt, rr + 2) : rt) : rr + 2;
        continue;
      }
      let rc = -1;
      for (const name of t.ops.keys()) {
        const r = isaMatchRank(term, name.toLowerCase());
        if (r >= 0 && (rc < 0 || r < rc)) rc = r;
      }
      if (rc < 0) { ok = false; break; }
      carrierTerms.push(term);
      rank += rc + 4;
    }
    if (!ok || !direct) continue;
    let carriers = [...t.ops.values()];
    if (carrierTerms.length) {
      carriers = carriers.filter(o => carrierTerms.every(
        term => isaMatchRank(term, o.name.toLowerCase()) >= 0));
    }
    if (!carriers.length) continue;
    out.tokens.total++;
    const kept = carriers.filter(o =>
      passCat(o.op.category || '') && passAttest(o.attest));
    const used = kept.some(o => o.used);
    if (!kept.length || (f.usedOnly && !used)) {
      out.tokens.filtered++;
      continue;
    }
    let nVks = 0, count = 0, unknown = false;
    for (const o of kept) {
      nVks += o.vks.size;
      if (o.count == null) unknown = true; else count += o.count.n;
    }
    out.tokens.items.push({ t, rank, roleHit, carriers: kept, used,
                            nVks, count, countUnknown: unknown,
                            kinds: t.kinds, roles: t.roles });
  }
  out.tokens.items.sort((a, b) => a.rank - b.rank || (b.used ? 1 : 0) - (a.used ? 1 : 0) || b.count - a.count
    || b.carriers.length - a.carriers.length || a.t.token.localeCompare(b.t.token));

  for (const v of index.vkeys) {
    let rank = 0, ok = true;
    for (const t of terms) {
      const r1 = isaMatchRank(t, v.lower), r2 = isaMatchRank(t, v.vkLower);
      // Opcode hex ranks below every named axis.
      const r3 = (v.hexLower && isOpcodeHexQuery(t) && isaMatchRank(t, v.hexLower) >= 0) ? 4 : -1;
      const cands = [r1, r2, r3].filter(x => x >= 0);
      const r = cands.length ? Math.min(...cands) : -1;
      if (r < 0) { ok = false; break; }
      rank += r;
    }
    if (!ok) continue;
    out.vkeys.total++;
    const row = attestMatrixRow(v.vk);
    const real = Array.isArray(row) && row.some(n => n > 0);
    if (!passCat(v.category) || !variantAttestPass(attestMode, row, archIdx) || (f.usedOnly && !(v.cov > 0 || real))) {
      out.vkeys.filtered++;
      continue;
    }
    out.vkeys.items.push({ ...v, rank });
  }
  out.vkeys.items.sort((a, b) => a.rank - b.rank || b.cov - a.cov || a.ik.localeCompare(b.ik));
  return out;
}

function isaHighlightTerms(escaped, terms) {
  if (!terms || !terms.length) return escaped;
  try {
    const re = new RegExp('(' + terms.map(
      t => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|') + ')', 'gi');
    return escaped.replace(re, '<mark>$1</mark>');
  } catch (_) { return escaped; }
}

function isaKindChips(kinds) {
  return [...kinds].sort((a, b) => ISA_KIND_ORDER.indexOf(a) - ISA_KIND_ORDER.indexOf(b))
    .map(k => `<span class="ml-kind ml-kind-${k.replace(/\s+/g, '-')}" title="${escapeHtml(ISA_KIND_LABEL[k] || k)}">${escapeHtml(k)}</span>`)
    .join('');
}

function renderIsaOpRow(o, terms, kb) {
  const hi = s => isaHighlightTerms(escapeHtml(String(s)), terms);
  const cov = o.covTotal > 0
    ? `<span class="isa-ev" title="Historical observations that route to this opcode's variants and rebuild bit-exact on ${escapeHtml(displayArch(state.arch))} (coverage_by_variant)">● ${o.covTotal.toLocaleString()} row${o.covTotal === 1 ? '' : 's'}</span>`
    : '';
  return `<a class="isa-row isa-oprow" href="${buildOpHash(o.name)}" data-kb="${kb}" data-nav="op" data-op="${escapeHtml(o.name)}">`
    + `<span class="isa-mnem-name">${hi(o.name)}</span>`
    + (o.desc ? `<span class="isa-op-desc">${hi(o.desc)}</span>` : '') + `<span class="isa-row-meta">`
    + `<span class="isa-cat-chip">${escapeHtml(o.category)}</span>`
    + `<span class="isa-vcount">${o.nVars} var${o.nVars === 1 ? '' : 's'}</span>` + cov
    + isaAttestPill(o.attest, `a variant of ${o.name}`) + `</span><span class="isa-open">↗</span></a>`;
}

function isaTokenUseBadge(item) {
  const a = displayArch(state.arch);
  if (item.count > 0) {
    // Partial sums are lower bounds: carriers whose record has not loaded contribute nothing.
    const ge = item.countUnknown ? '≥' : '';
    const geTip = item.countUnknown ? '. A lower bound: some carrying opcodes have no corpus record loaded yet' : '';
    return `<span class="ml-corpus ml-corpus-safe" title="${ge}${item.count.toLocaleString()} historical observations on ${escapeHtml(a)} carry .${escapeHtml(item.t.token)} across the shown opcodes (modifier_names / corpus_attest; always-printed constants inherit their carrying variant's coverage)${geTip}">● seen <b>${ge}${item.count.toLocaleString()}</b></span>`;
  }
  if (item.used) {
    return `<span class="ml-corpus ml-corpus-safe" title="corpus-used on ${escapeHtml(a)} (schema value_seen evidence; no per-token row count available)">● corpus-used</span>`;
  }
  if (item.countUnknown) {
    return `<span class="ml-corpus ml-corpus-na" title="no corpus record loaded yet for some carrying opcode(s) — expand to fetch the native attestation record">…</span>`;
  }
  return `<span class="ml-corpus ml-corpus-unobserved" title="encodable per the schema, but no real-cubin corpus evidence carries this token in the shown opcodes on ${escapeHtml(a)}">⚠ not observed</span>`;
}

function renderIsaCarrier(tok, o, terms) {
  const hi = s => isaHighlightTerms(escapeHtml(String(s)), terms);
  const bits = [...o.bits].sort((a, b) => parseInt(a) - parseInt(b) || String(a).localeCompare(String(b)));
  const bitsTxt = bits.slice(0, 3).join(' · ') + (bits.length > 3 ? ` +${bits.length - 3}` : '');
  const roles = [...o.roles];
  const cnt = o.count;
  const a = displayArch(state.arch);
  const cntHtml = cnt == null
    ? `<span class="ml-corpus ml-corpus-na" title="no modifier_names / native attestation record loaded for ${escapeHtml(o.name)} on ${escapeHtml(a)} yet">…</span>`
    : cnt.n > 0
      ? `<span class="ml-corpus ml-corpus-safe" title="${cnt.n.toLocaleString()} historical observations on ${escapeHtml(a)}${cnt.src === 'const' ? ' — inferred from carrying-variant coverage (always-printed constant)' : cnt.src === 'att' ? ' — native corpus_attest token rows' : ' — modifier_names token count'}">● ${cnt.n.toLocaleString()}${cnt.src === 'const' ? ' <span class="ml-corpus-inferred">const</span>' : ''}</span>`
      : `<span class="ml-corpus ml-corpus-unobserved" title="no historical observation carries .${escapeHtml(tok)} in ${escapeHtml(o.name)} on ${escapeHtml(a)}">⚠ not observed</span>`;
  const vks = [...o.vks.entries()];
  const chips = vks.slice(0, ISA_CAPS.carrierVks).map(([vk, ik]) => {
    const u = o.usedVks.has(vk) ? 'this' : (o.used ? 'op' : '');
    const useTxt = u === 'this' ? `.${tok} is corpus-used in this variant`
      : u === 'op' ? `.${tok} is corpus-used only in sibling variants of ${o.name}`
        : `.${tok} is corpus-unused in every variant of ${o.name}`;
    return `<a class="isa-vkey" href="${buildOpHash(o.name, vk)}" data-vk="${escapeHtml(vk)}" title="${escapeHtml(vk)}: ${escapeHtml(useTxt)}">${escapeHtml(ik)}${usageMarkHtml(u)}</a>`;
  }).join('');
  const more = vks.length > ISA_CAPS.carrierVks ? ` <span class="isa-more">+${vks.length - ISA_CAPS.carrierVks} more</span>` : '';
  return `<div class="isa-carrier">` + `<div class="isa-carrier-head">`
    + `<a class="isa-carrier-op" href="${buildOpHash(o.name)}" data-nav="op" data-op="${escapeHtml(o.name)}">${hi(o.name)}</a>`
    + isaKindChips(o.kinds)
    + (roles.length ? `<span class="isa-grp-id" title="modifier-group role name(s) the schema learner assigned">${hi(roles.join(', '))}</span>` : '')
    + `<span class="isa-grp-bits" title="Bit window(s) that encode this token in ${escapeHtml(o.name)}. 'always' = always-printed constant, 'cond' = condition-derived.">@${escapeHtml(bitsTxt)}</span>`
    + cntHtml + isaAttestPill(o.attest, `a carrying variant of .${tok} in ${o.name}`) + `</div>`
    + `<div class="isa-carrier-vks">${chips}${more}</div>` + `</div>`;
}

function renderIsaTokenRow(item, terms, kb) {
  const hi = s => isaHighlightTerms(escapeHtml(String(s)), terms);
  const t = item.t;
  const key = `tok:${t.token}`;
  const open = _isaState.open.has(key);
  const roles = [...item.roles];
  const rolesHtml = roles.length
    ? `<span class="isa-tok-roles${item.roleHit ? ' isa-rolehit' : ''}" title="modifier-group role name(s) the schema learner assigned to fields carrying this token">${hi(roles.slice(0, 4).join(', '))}${roles.length > 4 ? ` +${roles.length - 4}` : ''}</span>`
    : '';
  const carriers = item.carriers;
  const shown = carriers.slice(0, ISA_CAPS.carrierOps);
  return `<details class="isa-tok" data-key="${escapeHtml(key)}"${open ? ' open' : ''}>`
    + `<summary data-kb="${kb}">`
    + `<span class="isa-tok-name">.${hi(t.token)}</span>` + isaKindChips(item.kinds) + rolesHtml + `<span class="isa-row-meta">`
    + `<span class="isa-vcount">${carriers.length} opcode${carriers.length === 1 ? '' : 's'} · ${item.nVks} var${item.nVks === 1 ? '' : 's'}</span>`
    + isaTokenUseBadge(item) + `</span></summary>`
    + `<div class="isa-tok-body">${shown.map(o => renderIsaCarrier(t.token, o, terms)).join('')}` + (carriers.length > shown.length
      ? `<div class="isa-more">+${carriers.length - shown.length} more opcode${carriers.length - shown.length === 1 ? '' : 's'} carry .${escapeHtml(t.token)} — narrow the query (e.g. “${escapeHtml(t.token.toLowerCase())} &lt;opcode&gt;”)</div>` : '')
    + `</div></details>`;
}

function renderIsaVkRow(v, terms, kb) {
  const hi = s => isaHighlightTerms(escapeHtml(String(s)), terms);
  const cov = v.cov > 0
    ? `<span class="isa-ev" title="Historical observations routing to this variant that rebuild bit-exact on ${escapeHtml(displayArch(state.arch))} (coverage_by_variant)">● ${v.cov.toLocaleString()} row${v.cov === 1 ? '' : 's'}</span>`
    : '';
  return `<a class="isa-row isa-vkrow" href="${buildOpHash(v.op, v.vk)}" data-kb="${kb}" data-nav="vk" data-vk="${escapeHtml(v.vk)}">`
    + `<span class="isa-vk-ik">${hi(v.ik)}</span>` + `<span class="isa-vk-key">${hi(v.vk)}</span>`
    + `<span class="isa-row-meta">` + `<span class="isa-cat-chip">${escapeHtml(v.op)}</span>` + cov
    + isaAttestPill(isaAttestAgg([v.vk]), 'this variant') + `</span><span class="isa-open">↗</span></a>`;
}

function renderIsaResultsHtml(res) {
  const terms = res.terms;
  let kb = 0;
  const secs = [];
  const sec = (label, g, cap, render, hint) => {
    if (!g.total) return;
    const items = g.items.slice(0, cap);
    const rows = items.map(x => render(x, terms, kb++)).join('');
    const showing = g.items.length > cap ? ` · showing first ${cap}` : '';
    const hid = g.filtered ? ` · <span class="isa-filtered-note">${g.filtered} hidden by filters</span>` : '';
    secs.push(`<div class="isa-sec"><div class="isa-sec-head">${label} <b>${g.items.length}</b>${showing}${hid}${hint ? ` <span class="isa-sec-hint">${hint}</span>` : ''}</div>${rows}</div>`);
  };
  sec('Opcodes', res.ops, ISA_CAPS.ops, renderIsaOpRow,
      'click → Browse page');
  sec('Modifier tokens', res.tokens, ISA_CAPS.tokens, renderIsaTokenRow,
      'Expand to see variants and historical counts.');
  sec('Variant keys', res.vkeys, ISA_CAPS.vkeys, renderIsaVkRow,
      'click → variant page');
  return secs.join('');
}

function renderIsaLanding() {
  const examples = ['FFMA', '.RN', 'e2m1', 'imad wide'];
  return `<div class="isa-landing">
    <p>Search by instruction or modifier. Combine terms to narrow a result: <code>imad wide</code> finds WIDE on IMAD.</p>
    <div class="isa-landing-try">${examples.map(x => `<button type="button" class="isa-ex-chip" data-isa-q="${escapeHtml(x)}">${escapeHtml(x)}</button>`).join('')}</div>
    <p class="landing-note">↑ ↓ to choose a result · Enter to open · ← → to collapse or expand</p>
  </div>`;
}

let _isaInited = false;
let _isaTimer = null;
let _isaKbPos = -1;
const _isaState = { attest: 'all', usedOnly: false, cat: '', open: new Set(), lastQuery: null };

function isaFilters() {
  let attest = _isaState.attest || 'all';
  if (!attestAvailable()) attest = 'all';
  if (attest === 'this' && attestArchIndex(state.arch) < 0) attest = 'all';
  return { attest, usedOnly: !!_isaState.usedOnly,
           cat: _isaState.cat || '' };
}

function isaFiltersActive() {
  const f = isaFilters();
  return f.attest !== 'all' || f.usedOnly || !!f.cat;
}

function isaClearFilters() {
  _isaState.attest = 'all';
  _isaState.usedOnly = false;
  _isaState.cat = '';
  isaSyncFilterUi();
  doIsaSearch();
}

function isaPopulateFilterControls() {
  const attWrap = document.getElementById('isaAttestFilter');
  if (attWrap) {
    attWrap.style.display = attestAvailable() ? '' : 'none';
    const thisBtn = attWrap.querySelector('.mx-af[data-af="this"]');
    if (thisBtn) {
      const archIdx = attestArchIndex(state.arch);
      thisBtn.disabled = archIdx < 0;
      thisBtn.textContent = `real · ${displayArch(state.arch)}`;
      thisBtn.title = archIdx < 0 ? `${displayArch(state.arch)} publishes no attestation artifact, so per-SM filtering is unavailable here`
        : `Only results a real compiler emitted on ${displayArch(state.arch)} (corpus_attest native caches). A modifier token passes when a variant that carries it does.`;
      if (archIdx < 0 && _isaState.attest === 'this') _isaState.attest = 'all';
    }
  }
  const cats = [];
  for (const op of state.opList || []) { if (op.category && !cats.includes(op.category)) cats.push(op.category); }
  const catSel = document.getElementById('isaCatSel');
  if (catSel) {
    catSel.innerHTML = '<option value="">category: all</option>'
      + cats.map(c => `<option value="${escapeHtml(c)}">${escapeHtml(c)}</option>`).join('');
    catSel.value = cats.includes(_isaState.cat) ? _isaState.cat : (_isaState.cat = '', '');
  }
  isaSyncFilterUi();
}

function isaSyncFilterUi() {
  document.querySelectorAll('#isaAttestFilter .mx-af').forEach(b =>
    b.classList.toggle('active', b.dataset.af === (_isaState.attest || 'all')));
  const used = document.getElementById('isaUsedOnly');
  if (used) used.checked = !!_isaState.usedOnly;
  const catSel = document.getElementById('isaCatSel');
  if (catSel) catSel.value = _isaState.cat || '';
}

function initIsaSearch() {
  const input = document.getElementById('isaSearch');
  if (!input) return;
  if (!_isaInited) {
    _isaInited = true;
    lifecycle.listen(input, 'input', () => {
      lifecycle.cancelTimeout(_isaTimer);
      // The rows no longer match the edited query: drop the cursor so Enter cannot activate a stale row.
      if (_isaKbPos >= 0) {
        isaKbRows()[_isaKbPos]?.classList.remove('isa-kb-active');
        _isaKbPos = -1;
      }
      _isaTimer = lifecycle.timeout(doIsaSearch, 120);
    });
    lifecycle.listen(input, 'keydown', onIsaInputKey);
    lifecycle.listen(document.getElementById('isaExpandAll'), 'click', () => isaToggleAll(true));
    lifecycle.listen(document.getElementById('isaCollapseAll'), 'click', () => isaToggleAll(false));
    lifecycle.listen(document.getElementById('isaAttestFilter'), 'click', e => {
      const b = e.target.closest('.mx-af[data-af]');
      if (!b || b.disabled) return;
      _isaState.attest = b.dataset.af;
      isaSyncFilterUi();
      doIsaSearch();
    });
    lifecycle.listen(document.getElementById('isaUsedOnly'), 'change', e => {
      _isaState.usedOnly = !!e.target.checked;
      doIsaSearch();
    });
    lifecycle.listen(document.getElementById('isaCatSel'), 'change', e => {
      _isaState.cat = e.target.value;
      doIsaSearch();
    });
    const results = document.getElementById('isaResults');
    if (results) {
      lifecycle.listen(results, 'click', onIsaResultsClick);
      // 'toggle' does not bubble; open state must survive re-renders.
      lifecycle.listen(results, 'toggle', onIsaTokenToggle, true);
    }
    lifecycle.listen(document.getElementById('isaStatus'), 'click', onIsaResultsClick);
  }
  isaPopulateFilterControls();
  if (state.isaQuery != null && input.value !== state.isaQuery) { input.value = state.isaQuery; }
  input.focus();
  doIsaSearch();
}

function isaToggleAll(open) {
  document.querySelectorAll('#isaResults details.isa-tok').forEach(d => {
    d.open = open;
  });
}

function onIsaResultsClick(e) {
  // Rows are real arch-qualified anchors: a plain click navigates natively, modified clicks are never swallowed.
  if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  const ex = e.target.closest('[data-isa-q]');
  if (ex) {
    e.preventDefault();
    const input = document.getElementById('isaSearch');
    if (input) { input.value = ex.dataset.isaQ || ex.getAttribute('data-isa-q') || ''; input.focus(); }
    doIsaSearch();
    return;
  }
  if (e.target.closest('.isa-clear-filters')) { isaClearFilters(); return; }
  const cp = e.target.closest('[data-copy]');
  if (cp) {
    e.preventDefault();
    e.stopPropagation();
    navigator.clipboard?.writeText(cp.dataset.copy || '');
    cp.classList.add('isa-copied');
    lifecycle.timeout(() => cp.classList.remove('isa-copied'), 500);
  }
}

function onIsaTokenToggle(e) {
  const d = e.target;
  if (!d || !d.classList || !d.classList.contains('isa-tok')) return;
  const key = d.dataset.key;
  if (!key) return;
  if (d.open) {
    _isaState.open.add(key);
    isaFetchCarrierAttest(key.slice(4));
  } else { _isaState.open.delete(key); }
}

// The memo key carries attestObserved.size, so the query re-runs. Only a fetch that can still change state
// counts as a job, or re-rendering an open <details> re-fires toggle and loops.
function isaFetchCarrierAttest(token) {
  if (!archCapability('attestation')) return;
  const t = isaIndex().tokens.find(x => x.token === token);
  if (!t) return;
  const jobs = [];
  for (const o of [...t.ops.values()].slice(0, ISA_CAPS.carrierOps)) {
    if (o.count != null) continue;
    if (state.modNames?.[o.name]) continue;
    if (state.attestObserved.has(`${state.arch}|${o.name}`)) continue;
    jobs.push(ensureAttestObserved(o.op));
  }
  if (!jobs.length) return;
  const q = (document.getElementById('isaSearch')?.value || '').trim();
  Promise.allSettled(jobs).then(lifecycle.guard(() => {
    const input = document.getElementById('isaSearch');
    if (state.view !== 'isa' || !input || input.value.trim() !== q) return;
    doIsaSearch();
  }));
}

function isaKbRows() { return [...document.querySelectorAll('#isaResults [data-kb]')]; }

function isaKbMove(delta) {
  const rows = isaKbRows();
  if (!rows.length) return;
  rows[_isaKbPos]?.classList.remove('isa-kb-active');
  _isaKbPos = Math.min(rows.length - 1, Math.max(0, _isaKbPos + delta));
  const row = rows[_isaKbPos];
  row.classList.add('isa-kb-active');
  row.scrollIntoView({ block: 'nearest' });
}

function isaKbActivate() {
  const row = isaKbRows()[_isaKbPos];
  if (!row) return;
  if (row.dataset.nav === 'op') { openOpHere(row.dataset.op); return; }
  if (row.dataset.nav === 'vk') { isaOpenVariant(row.dataset.vk); return; }
  const d = row.closest('details.isa-tok');
  if (d) d.open = !d.open;
}

function onIsaInputKey(e) {
  if (e.key === 'Enter') {
    lifecycle.cancelTimeout(_isaTimer);
    if (_isaKbPos >= 0) { e.preventDefault(); isaKbActivate(); return; }
    doIsaSearch();
    return;
  }
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    isaKbMove(e.key === 'ArrowDown' ? 1 : -1);
    return;
  }
  if ((e.key === 'ArrowRight' || e.key === 'ArrowLeft') && _isaKbPos >= 0) {
    const d = isaKbRows()[_isaKbPos]?.closest('details.isa-tok');
    if (d) { e.preventDefault(); d.open = e.key === 'ArrowRight'; }
  }
}

function isaOpenVariant(vk) {
  if (!vk) return false;
  vk = state.synthAlias?.get(vk) || vk;
  let opName = null;
  for (const op of (state.opList || [])) { if (op.variants.some(v => v.key === vk)) { opName = op.name; break; } }
  if (!opName) return false;
  // From another view the variant opens in the drawer's Encoding lab; on Browse the atlas opens on its form.
  if (opLinkTarget(state.view) === 'drawer') openOpDrawer();
  else { state.atlasRoute = { pins: [], ops: [], form: vk }; switchView('browse'); }
  if (state.fp64Filter || state.selectedCategories.size) {
    state.fp64Filter = false; state.selectedCategories.clear();
  }
  selectOp(opName);
  state.selectedVariant = vk;
  renderDetail();
  // selectOp wrote history with the default variant: this entry must land on this one.
  replaceNav();
  document.querySelector(`.opcode-item[data-op="${opName}"]`)?.scrollIntoView({ block: 'center' });
  return true;
}

// replaceState, so typing never stacks history entries.
function isaPersistHash(q) {
  if (state.view !== 'isa') return;
  const raw = location.hash ? safeDecodeHash(location.hash.slice(1)) : '';
  const parts = raw.split('/').filter(p => p && !p.startsWith('iq:'));
  if (q) parts.push(searchHashPart(q, 'iq'));
  const h = '#' + parts.join('/');
  if (h !== location.hash) history.replaceState(null, '', h);
}

function doIsaSearch() {
  const input = document.getElementById('isaSearch');
  const status = document.getElementById('isaStatus');
  const results = document.getElementById('isaResults');
  if (!input || !results) return;
  const q = input.value.trim();
  state.isaQuery = q;
  isaPersistHash(q);
  const fresh = _isaState.lastQuery !== q;
  if (fresh) {
    _isaState.open = new Set();
    _isaState.lastQuery = q;
  }
  _isaKbPos = -1;
  if (q.length < 2) {
    if (status) status.textContent = q ? 'type at least 2 characters' : '';
    updateIsaComboBand('');
    updateIsaFormsBand('');
    results.innerHTML = renderIsaLanding();
    return;
  }
  const t0 = performance.now();
  const res = isaSearchIndex(isaIndex(), q, isaFilters());
  if (fresh) {
    for (const it of res.tokens.items.slice(0, ISA_CAPS.tokens)) {
      _isaState.open.add(`tok:${it.t.token}`);
      isaFetchCarrierAttest(it.t.token);
    }
  }
  renderIsaResults(res, performance.now() - t0);
}

function renderIsaResults(res, ms) {
  const status = document.getElementById('isaStatus');
  const results = document.getElementById('isaResults');
  const q = _isaState.lastQuery || '';
  queueMicrotask(lifecycle.guard(() => { updateIsaComboBand(q); updateIsaFormsBand(q); }));
  const kept = res.ops.items.length + res.tokens.items.length + res.vkeys.items.length;
  const filtered = res.ops.filtered + res.tokens.filtered + res.vkeys.filtered;
  const clearBtn = filtered && isaFiltersActive()
    ? ` <button type="button" class="isa-clear-filters ptx-toolbar-btn">clear filters</button>` : '';
  if (!kept && !filtered) {
    if (status) status.innerHTML = `no opcode, modifier token or variant key matches “<code>${escapeHtml(q)}</code>”`;
    results.innerHTML = `<div class="isa-empty">Nothing in the ${escapeHtml(displayArch(state.arch))} schema matches <code>${escapeHtml(q)}</code>.<br>`
      + `Matching is substring-based over opcode names, split modifier tokens and variant keys — try fewer letters, or a component of a compound (search <code>e2m1</code>, not <code>E5M2x4.E2M1x4</code>).</div>`;
    return;
  }
  if (status) {
    const n = (x, w) => `<b>${x}</b> ${w}${x === 1 ? '' : 's'}`;
    status.innerHTML = `${n(res.ops.items.length, 'opcode')} · ${n(res.tokens.items.length, 'modifier token')} · ${n(res.vkeys.items.length, 'variant key')} match “<code>${escapeHtml(q)}</code>” · ${Math.round(ms)}ms`
      + (filtered ? ` · <span class="isa-filtered-note">${filtered} hidden by filters</span>${clearBtn}` : '');
  }
  results.innerHTML = kept ? renderIsaResultsHtml(res)
    : `<div class="isa-empty">All ${filtered} match${filtered === 1 ? '' : 'es'} for <code>${escapeHtml(q)}</code> are hidden by the active filters.${clearBtn}</div>`;
}

function _isaFormsBandEl() {
  let band = document.getElementById('isaFormsBand');
  if (!band) {
    const results = document.getElementById('isaResults');
    if (!results || !results.parentNode) return null;
    band = document.createElement('div');
    band.id = 'isaFormsBand';
    results.parentNode.insertBefore(band, results.nextSibling);
  }
  return band;
}

function updateIsaFormsBand(q) {
  const band = _isaFormsBandEl();
  if (!band) return;
  // an answer stays for the same query on the same architecture only; a cleared field forgets it
  if (!q || !q.trim()) { band.innerHTML = ''; band.dataset.q = ''; band.dataset.fired = ''; return; }
  const key = `${state.arch || state.archPrimary}\n${q}`;
  if (band.dataset.q === key && band.dataset.fired === '1') return;
  band.dataset.q = key; band.dataset.fired = '';
  const label = state.publicInstall ? 'find plain text in all schema-legal forms' : 'search all schema-legal forms';
  const hint = state.publicInstall
    ? 'Try FFMA. “Any order” matches each word as plain text anywhere in the form.'
    : `regex over every router-attributed form of the ${escapeHtml(displayArch(state.arch))} schema — including forms no compiler ever emitted`;
  band.innerHTML =
    `<div class="isa-forms-offer">` +
    `<button type="button" class="ptx-toolbar-btn" id="isaFormsGo">⌕ ${label}</button>` +
    ` <label class="isa-forms-anyorder"><input type="checkbox" id="isaFormsAnyOrder"> any order</label>` +
    ` <span class="isa-forms-hint">${hint}</span>` +
    `</div><div id="isaFormsOut"></div>`;
  const go = band.querySelector('#isaFormsGo');
  if (go) lifecycle.listen(go, 'click', () => runIsaFormsSearch(q, 0));
}

async function runIsaFormsSearch(q, offset) {
  const band = _isaFormsBandEl();
  const out = band && band.querySelector('#isaFormsOut');
  if (!out) return;
  const anyOrder = !!band.querySelector('#isaFormsAnyOrder')?.checked;
  band.dataset.fired = '1';
  out.innerHTML = `<div class="isa-forms-pending">searching the form index…</div>`;
  let d;
  try {
    const r = await lifecycle.fetch(`/api/isa_forms?arch=${encodeURIComponent(state.arch || state.archPrimary)}`
      + `&q=${encodeURIComponent(q)}&any_order=${anyOrder ? 1 : 0}&offset=${offset}&limit=50`);
  if (!lifecycle.alive) return;
    if (r.status === 404) {
      out.innerHTML = `<div class="isa-forms-refused">This viewer does not serve the form search. The command line does: <code>uv run sass-isa/tools/isa_forms.py search --arch ${escapeHtml(state.arch || '')} --q '${escapeHtml(q)}'</code></div>`;
      return;
    }
    d = await r.json();
  if (!lifecycle.alive) return;
  } catch (e) {
  if (!lifecycle.alive) return;
    out.innerHTML = `<div class="isa-forms-refused">form search unreachable: ${escapeHtml(String(e))}</div>`;
    return;
  }
  if (!d.ok) {
    out.innerHTML = `<div class="isa-forms-refused">REFUSED: ${escapeHtml(d.error || 'unknown')}`
      + (d.remedy ? `<br>remedy: <code>${escapeHtml(d.remedy)}</code>` : '') + `</div>`;
    return;
  }
  const badge = (r) => {
    if (r.oracle === 'illegal' || r.oracle === 'mismatch')
      return `<span class="form-badge form-defect" title="The schema calls this legal but nvdisasm ${r.oracle === 'illegal' ? 'refuses the word' : 'renders it differently'}: a schema defect, surfaced, not hidden">DEFECT:${r.oracle}</span>`;
    if (r.prov === 'corpus')
      return `<span class="form-badge form-corpus" title="Seen ${r.corpus_n.toLocaleString()} times in the historical sample. The count is per (variant, head); operand-modifier combinations are not jointly counted.">corpus ${r.corpus_n.toLocaleString()}</span>`;
    if (r.prov === 'offcorpus' || r.oracle === 'ok')
      return `<span class="form-badge form-oracle" title="Absent from the historical sample, but nvdisasm decodes it">oracle-verified</span>`;
    return `<span class="form-badge form-hypothesis" title="Schema-legal, never witnessed, not yet oracle-checked: a hypothesis, not a fact">hypothesis</span>`;
  };
  const rows = (d.rows || []).map(r =>
    `<div class="form-row">${badge(r)}<a class="form-vk" href="${buildOpHash(r.base, r.vk.split('|')[0])}">${escapeHtml(r.vk)}</a><code class="form-text">${escapeHtml(r.text)}</code></div>`).join('');
  const shown = offset + (d.rows || []).length;
  const more = d.total_matches > shown ? ` <button type="button" class="ptx-toolbar-btn" id="isaFormsMore">next 50</button>` : '';
  const capNote = (d.capped && d.capped.length)
    ? `<div class="isa-forms-caps">⚠ ${d.capped.length} variant${d.capped.length === 1 ? '' : 's'} exceeded the enumeration cap and are NOT searched: ${d.capped.map(c => escapeHtml(c.vk)).join(', ')}</div>` : '';
  const zeroNote = (d.zero_legal && d.zero_legal.length)
    ? `<div class="isa-forms-zero">${d.zero_legal.length} variants have ZERO router-legal forms (schema findings — see meta.json)</div>` : '';
  const enumV = d.enumerator_version ? `enumerator v${d.enumerator_version}` : 'enumerator unversioned (pre-v3 build)';
  out.innerHTML =
    `<div class="isa-forms-head">showing <b>${(d.rows || []).length ? (offset + 1) + '–' + shown : 0}</b> of <b>${d.total_matches.toLocaleString()}</b> matches — searched <b>${d.total_forms.toLocaleString()}</b> forms exactly <span class="form-badge" title="Counts compare only between indexes built by the same enumerator version: what counts as a form changes between versions">${enumV}</span>${more}</div>`
    + rows + capNote + zeroNote + `<div class="isa-forms-foot">${escapeHtml(d.granularity_note || '')}</div>`;
  const moreBtn = out.querySelector('#isaFormsMore');
  if (moreBtn) lifecycle.listen(moreBtn, 'click', () => runIsaFormsSearch(q, shown));
}

export { _isaFormsBandEl, doIsaSearch, initIsaSearch, updateIsaFormsBand };
