// Encoding lab helpers: the field combo picker, witnesses, branch-target law and bit regions.
import { BIT_WIDTH, IC_BITS, escapeHtml, lifecycle, lsGet, lsSet, placeholderKind, state } from './core.js';
import { copyWithFlash, fetchJson } from './nav.js';
import { derivedSentinelsForOperand, flagCompatFor, operandContainingGroup } from './modifiers.js';
import { siblingSeenFor } from './decode.js';

// On by default. The selected value is never hidden.
let HIDE_BAD_OPTS = lsGet('hideBadOpts') !== '0';
function setHideBadOpts(on) { HIDE_BAD_OPTS = on; }

// A <select> with tens of thousands of options locks the page, so big fields get a type-to-filter combo
// whose options exist only while the panel is open.

// '?' = not in the table, 'ø' = the empty token.
function comboDisplayToken(tok) { return tok == null ? '?' : (tok === '' ? 'ø' : '.' + tok); }

// Parity with the <select> path: hide-reserved keeps the current value, illegal stay disabled.
function comboVisibleOptions(opts, query, curVal, hideBad) {
  const q = String(query || '').trim().toLowerCase();
  const out = [];
  for (const o of opts) {
    if (hideBad && o.reserved && o.value !== curVal) continue;
    if (q && !o.label.toLowerCase().includes(q)) continue;
    out.push(o);
  }
  return out;
}

// Never illegal, reserved excluded while hidden; exact label, then case-insensitive, then the dot optional.
function comboResolveToken(opts, text, hideBad) {
  const t = String(text || '').trim();
  if (!t) return null;
  const tl = t.toLowerCase();
  const cand = opts.filter(x => x.seen !== 'illegal' && !(hideBad && x.reserved));
  return cand.find(x => x.label === t) || cand.find(x => x.label.toLowerCase() === tl)
      || cand.find(x => x.label.toLowerCase() === '.' + tl) || null;
}

// An exact typed token beats the auto-highlighted first match; the highlight wins only when arrow-navigated to.
function comboEnterChoice(popItems, active, navigated, opts, text, hideBad) {
  const hi = popItems && active >= 0 && popItems[active] && popItems[active].seen !== 'illegal' ? popItems[active] : null;
  if (navigated && hi) return hi;
  return comboResolveToken(opts, text, hideBad) || hi;
}

// Facets: a picker over a non-orthogonal table. Compound values print several tokens and the legal set is a
// sparse subset of the cross-product, so a choice is offered only when a legal value has it with the other
// facets. Every choice is a lookup, nothing invented.

function comboTokensOf(label) {
  const t = String(label || '');
  if (t.startsWith('(illegal')) return null;
  if (!t.startsWith('.')) return [];
  return t.slice(1).split('.').filter(Boolean);
}

// The current value is not special.
function comboFacetPool(opts, hideBad) {
  const pool = [];
  for (const o of opts) {
    if (o.seen === 'illegal') continue;
    if (hideBad && o.reserved) continue;
    const toks = comboTokensOf(o.label);
    if (toks === null) continue;
    pool.push({ o, toks });
  }
  return pool;
}

function comboFacetView(toks, optionalSet) {
  const opt = new Set(), core = [];
  for (const t of toks) { if (optionalSet.has(t)) opt.add(t); else core.push(t); }
  return { opt, core };
}

// Insertion pairs (a value equal to another plus one token) name optional tokens; two that never co-occur
// form one facet. If core lengths still differ, no facets: guessing a blank slot would invent one.
// Remaining core tokens are slotted by position; a constant core slot shows as a fixed chip.
function comboBuildFacets(opts, hideBad) {
  const pool = comboFacetPool(opts, hideBad);
  if (!pool.length) return [];
  const freq = new Map(), posSum = new Map();
  let compound = false;
  for (const { toks } of pool) {
    if (toks.length > 1) compound = true;
    toks.forEach((t, i) => {
      freq.set(t, (freq.get(t) || 0) + 1);
      posSum.set(t, (posSum.get(t) || 0) + i);
    });
  }
  if (!compound) return [];
  const n = pool.length;
  const together = new Map();
  for (const { toks } of pool) {
    const uniq = [...new Set(toks)];
    for (const a of uniq) {
      let s = together.get(a);
      if (!s) { s = new Set(); together.set(a, s); }
      for (const b of uniq) if (b !== a) s.add(b);
    }
  }
  const exclusive = (a, b) => !(together.get(a) || new Set()).has(b);
  const SEP = String.fromCharCode(1);
  const keyOf = arr => arr.join(SEP);
  const full = new Set();
  const sortedLists = [];
  for (const { toks } of pool) {
    const srt = toks.slice().sort();
    const k = keyOf(srt);
    if (!full.has(k)) { full.add(k); sortedLists.push(srt); }
  }
  const optional = new Set();
  for (const srt of sortedLists) {
    for (let i = 0; i < srt.length; i++) {
      if (i > 0 && srt[i] === srt[i - 1]) continue;
      const rest = srt.slice(0, i).concat(srt.slice(i + 1));
      if (full.has(keyOf(rest))) optional.add(srt[i]);
    }
  }
  // Differing core lengths mean an optional token with no base value.
  const coreLen = toks => toks.reduce((acc, t) => acc + (optional.has(t) ? 0 : 1), 0);
  {
    let L = -1;
    for (const { toks } of pool) {
      const l = coreLen(toks);
      if (L < 0) L = l; else if (l !== L) return [];
    }
  }
  // Grown greedily so each facet stays pairwise exclusive.
  const optToks = [...optional].sort((a, b) =>
    (freq.get(b) - freq.get(a)) || (a < b ? -1 : a > b ? 1 : 0));
  const optFacets = [];
  for (const t of optToks) {
    let home = null;
    for (const f of optFacets) if (f.tokens.every(u => exclusive(t, u))) { home = f; break; }
    if (home) home.tokens.push(t); else optFacets.push({ kind: 'opt', tokens: [t] });
  }
  const views = pool.map(({ toks }) => comboFacetView(toks, optional));
  let maxCore = 0;
  for (const v of views) if (v.core.length > maxCore) maxCore = v.core.length;
  const coreFacets = [];
  for (let i = 0; i < maxCore; i++) {
    const seen = new Map();
    let have = 0;
    for (const v of views) { if (i < v.core.length) { have++; seen.set(v.core[i], (seen.get(v.core[i]) || 0) + 1); } }
    const tokens = [...seen.keys()].sort((a, b) =>
      (seen.get(b) - seen.get(a)) || (a < b ? -1 : a > b ? 1 : 0));
    coreFacets.push({ kind: 'core', slot: i, tokens, optional: have < n,
                      constant: tokens.length === 1 && have === n });
  }
  const out = [];
  for (const f of optFacets) {
    f.optional = true;
    f.pos = f.tokens.reduce((acc, t) => acc + posSum.get(t) / freq.get(t), 0) / f.tokens.length;
    out.push(f);
  }
  for (const f of coreFacets) {
    let s = 0, c = 0;
    pool.forEach(({ toks }, k) => {
      const v = views[k];
      if (f.slot >= v.core.length) return;
      const tok = v.core[f.slot];
      let seenCore = -1;
      for (let j = 0; j < toks.length; j++) {
        if (!optional.has(toks[j])) seenCore++;
        if (seenCore === f.slot && toks[j] === tok) { s += j; c++; break; }
      }
    });
    f.pos = c ? s / c : f.slot;
    out.push(f);
  }
  out.sort((a, b) => a.pos - b.pos);
  // Values that differ in no slot are not compound in any useful way.
  return out.some(f => !f.constant) ? out : [];
}

function comboFacetOptionalSet(facets) {
  const s = new Set();
  for (const f of facets) if (f.kind === 'opt') for (const t of f.tokens) s.add(t);
  return s;
}

function comboFacetTokenOf(facet, view) {
  if (facet.kind === 'core') return facet.slot < view.core.length ? view.core[facet.slot] : '';
  for (const t of facet.tokens) if (view.opt.has(t)) return t;
  return '';
}

function comboFacetSelection(facets, label) {
  const toks = comboTokensOf(label) || [];
  const view = comboFacetView(toks, comboFacetOptionalSet(facets));
  return facets.map(f => comboFacetTokenOf(f, view));
}

// sel[i]: a token of facet i, '' for "(none)", undefined for "any".
function comboFacetMatches(opts, facets, sel, hideBad) {
  const optSet = comboFacetOptionalSet(facets);
  const out = [];
  for (const { o, toks } of comboFacetPool(opts, hideBad)) {
    const view = comboFacetView(toks, optSet);
    let ok = true;
    for (let i = 0; i < facets.length && ok; i++) {
      const want = sel[i];
      if (want == null) continue;
      if (comboFacetTokenOf(facets[i], view) !== want) ok = false;
    }
    if (ok) out.push(o);
  }
  return out;
}

// Reachable from the current selection by changing that facet alone; count 0 renders greyed.
function comboFacetChoices(opts, facets, sel, hideBad) {
  const optSet = comboFacetOptionalSet(facets);
  const pool = comboFacetPool(opts, hideBad).map(({ o, toks }) =>
    ({ o, shown: facets.map(f => comboFacetTokenOf(f, comboFacetView(toks, optSet))) }));
  return facets.map((f, i) => {
    const alts = f.optional ? ['', ...f.tokens] : f.tokens.slice();
    if (f.constant) return [{ token: f.tokens[0], count: pool.length }];
    return alts.map(t => {
      let count = 0;
      for (const { shown } of pool) {
        let ok = shown[i] === t;
        for (let j = 0; j < facets.length && ok; j++) {
          if (j === i || sel[j] == null) continue;
          if (shown[j] !== sel[j]) ok = false;
        }
        if (ok) count++;
      }
      return { token: t, count };
    });
  });
}

// The lowest with corpus evidence on this variant, else in a sibling, else the lowest.
function comboPickBest(matches) {
  if (!matches.length) return null;
  const rank = o => o.seen === 'this' ? 0 : o.seen === 'sibling' ? 1 : 2;
  let best = matches[0];
  for (const o of matches) { if (rank(o) < rank(best) || (rank(o) === rank(best) && o.value < best.value)) best = o; }
  return best;
}

function comboCountText(shown, total, hiddenReserved) {
  const n = Number(shown).toLocaleString(), all = Number(total).toLocaleString();
  const base = shown === total ? `${all} values` : `${n} of ${all} values`;
  return hiddenReserved > 0 ? `${base} · ${Number(hiddenReserved).toLocaleString()} reserved hidden` : base;
}

// One rule for every arch, so an instruction never looks flat on one SM and orthogonal on another.
const COMBO_MIN_OPTIONS = 40;
function comboWantsCombo(opts, facets) { return !!opts && (opts.length > COMBO_MIN_OPTIONS || (facets && facets.some(f => !f.constant))); }

// Exact match first, else the closest legal value carrying the token (coupled slots).
function comboFacetApply(opts, facets, sel, i, token, hideBad) {
  const want = sel.slice(); want[i] = token;
  const exact = comboFacetMatches(opts, facets, want, hideBad);
  if (exact.length) return comboPickBest(exact);
  const only = facets.map((f, j) => (j === i ? token : null));
  const cands = comboFacetMatches(opts, facets, only, hideBad);
  if (!cands.length) return null;
  const optSet = comboFacetOptionalSet(facets);
  let bestScore = -1, pool = [];
  for (const o of cands) {
    const view = comboFacetView(comboTokensOf(o.label) || [], optSet);
    let score = 0;
    for (let j = 0; j < facets.length; j++) {
      if (j === i) continue;
      if (comboFacetTokenOf(facets[j], view) === sel[j]) score++;
    }
    if (score > bestScore) { bestScore = score; pool = [o]; }
    else if (score === bestScore) pool.push(o);
  }
  return comboPickBest(pool);
}

// `apply(opt)` re-renders and tears this DOM down; every listener lives inside the root.
function bindFieldCombo(root, opts, curVal, apply) {
  const inp = root.querySelector('.field-combo-input');
  const btn = root.querySelector('.field-combo-btn');
  if (!inp) return;
  const shownValue = inp.value;
  const CHUNK = 400;
  let pop = null, items = [], active = -1, typed = false, navigated = false;
  let chunkN = 0, appendChunk = null;
  const close = () => {
    if (pop) { pop.remove(); pop = null; }
    items = []; active = -1; navigated = false; chunkN = 0; appendChunk = null;
  };
  // An unrendered highlight would be invisible yet apply on Enter.
  const ensureRendered = (i) => { while (pop && appendChunk && chunkN <= i && chunkN < items.length) appendChunk(); };
  const setActive = (i) => {
    if (!pop) return;
    if (i >= 0) ensureRendered(i);
    const rows = pop.querySelectorAll('.fc-item');
    if (active >= 0 && rows[active]) rows[active].classList.remove('active');
    active = i;
    if (active >= 0 && rows[active]) {
      rows[active].classList.add('active');
      rows[active].scrollIntoView({ block: 'nearest' });
    }
  };
  const rowFor = (o, i) => {
    const el = document.createElement('div');
    el.className = 'fc-item' + (o.seen === 'sibling' ? ' opt-sibling' : o.seen === 'illegal' ? ' opt-illegal'
       : o.seen === 'none' ? ' opt-unseen' : '') + (o.reserved ? ' opt-rsv' : '') + (o.value === curVal ? ' fc-cur' : '');
    el.textContent = o.label;
    el.title = `value ${o.value}` + (o.seen === 'illegal' ? ' — nvdisasm rejects this encoding' : '');
    el.dataset.i = i;
    return el;
  };
  const open = (query) => {
    close();
    items = comboVisibleOptions(opts, query, curVal, HIDE_BAD_OPTS);
    pop = document.createElement('div');
    pop.className = 'field-combo-pop';
    const count = document.createElement('div');
    count.className = 'fc-count';
    // "6 of 6,144 values, 6,138 reserved hidden" reads as a fact; a bare "6 of 6,144" read as a broken search.
    const hiddenRsv = HIDE_BAD_OPTS ? opts.filter(o => o.reserved && o.value !== curVal && o.seen !== 'illegal').length : 0;
    count.textContent = comboCountText(items.length, opts.length, hiddenRsv);
    pop.appendChild(count);
    chunkN = 0;
    appendChunk = () => {
      const frag = document.createDocumentFragment();
      for (const end = Math.min(chunkN + CHUNK, items.length); chunkN < end; chunkN++) { frag.appendChild(rowFor(items[chunkN], chunkN)); }
      pop.appendChild(frag);
    };
    appendChunk();
    lifecycle.listen(pop, 'scroll', () => {
      if (chunkN < items.length && pop.scrollTop + pop.clientHeight > pop.scrollHeight - 240) appendChunk();
    });
    // mousedown would blur and close the input.
    lifecycle.listen(pop, 'mousedown', e => e.preventDefault());
    lifecycle.listen(pop, 'click', e => {
      const it = e.target.closest('.fc-item');
      if (!it) return;
      const o = items[Number(it.dataset.i)];
      if (o && o.seen !== 'illegal') apply(o);
    });
    root.appendChild(pop);
    // `navigated` stays false so Enter still prefers an exact typed token.
    setActive(items.findIndex(o => o.seen !== 'illegal'));
  };
  // Clamped, not wrapping: wrapping would force-materialize a giant table.
  const move = (d) => {
    if (!pop) { open(typed ? inp.value : ''); return; }
    if (!items.length) return;
    let i = active < 0 ? (d > 0 ? -1 : items.length) : active;
    do { i += d; } while (i >= 0 && i < items.length && items[i].seen === 'illegal');
    if (i < 0 || i >= items.length) return;
    navigated = true;
    setActive(i);
  };
  lifecycle.listen(inp, 'focus', () => { typed = false; inp.select(); });
  lifecycle.listen(inp, 'blur', () => { close(); inp.value = shownValue; });
  lifecycle.listen(inp, 'input', () => { typed = true; open(inp.value); });
  lifecycle.listen(inp, 'keydown', (e) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); move(1); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); move(-1); }
    else if (e.key === 'Enter') {
      e.preventDefault();
      const o = comboEnterChoice(pop ? items : null, active, navigated,
                                 opts, inp.value, HIDE_BAD_OPTS);
      if (o) apply(o);
      else {
        inp.classList.add('invalid');
        lifecycle.timeout(() => inp.classList.remove('invalid'), 500);
      }
    } else if (e.key === 'Escape') {
      if (pop || typed) { e.preventDefault(); e.stopPropagation(); }
      close(); inp.value = shownValue; typed = false;
    }
    else if (e.key === 'Tab') close();
  });
  if (btn) {
    lifecycle.listen(btn, 'mousedown', (e) => {
      e.preventDefault();
      if (pop) { close(); return; }
      inp.focus({ preventScroll: true });
      typed = false;
      open('');
    });
  }
}

// Arch-correct by construction, unlike assembling `sample_disasm`, which can be stale or miss a constant modifier.
function canonicalModifierWitnessValue(g) {
  const learned = Number.isInteger(g?.witness_value) ? g.witness_value : null;
  const values = g?.values;
  // Some older groups publish no value table.
  if (!values || typeof values !== 'object') return learned;

  const status = g.value_status || g.valueStatus || {};
  const seen = new Set((g.value_seen || g.valueSeen || []).map(String));
  const clean = Object.keys(values).map(Number).filter(Number.isInteger).filter(i => {
      const k = String(i);
      return status[k] !== 'illegal' && values[k] != null && !placeholderKind(values[k]);
    }).sort((a, b) => a - b);

  // A stale witness must never make a reserved spelling the default.
  if (learned != null && clean.includes(learned)) return learned;
  if (clean.length) return clean.find(i => seen.has(String(i))) ?? clean[0];
  // An all-reserved group has no clean encoding; the async witness can still replace the learned word.
  return learned;
}

// No in-browser witness constructor on purpose: seeding is certified channel -> samples.json -> async
// /api/witness. Two mirrored constructors drifted by thousands of seeds before unification.

// null when the seed is certified or verified, or for an honest per-variant miss on a healthy channel. A
// missing, stale or rejected channel is said out loud: a synthesized seed that looks like evidence is E0325.
function witnessChannelNotice(seedCertified, defaults, status) {
  if (seedCertified) return null;
  if (defaults && Object.keys(defaults).length) return null;
  if (status === 'loading') return 'loading certified defaults…';
  if (status === 'stale-schema')
    return 'certified defaults suppressed: witnesses.json is stale for this '
      + 'schema generation — rebuild with serve.py --build-witnesses';
  if (status === 'rejected')
    return 'certified defaults unavailable: witnesses.json failed validation';
  if (status === 'missing' || status === 'legacy-no-defaults')
    return 'no certified defaults for this SM: witnesses.json has not been built';
  // A shared studio keeps nvdisasm off, so it serves no default another nvdisasm certified: information,
  // in the sentence the same answer carries (/api/witness_defaults off_note), which the lab shows without a
  // warning sign (app/bitedit.js, app/detail.js).
  if (status === 'off' && state.witnessDefaultsOffNote) return state.witnessDefaultsOffNote;
  return 'certified defaults unavailable for this SM';
}

function certifiedWitnessIc(v, defaults = state.witnessDefaults) {
  const row = defaults?.[v?.key];
  if (row?.contract !== 'sass-isa-certified-default-witness-v1'
      || row.vk !== v?.key || typeof row.ic_hex !== 'string' || row.schema_sass !== row.oracle_sass
      || !/^(?:0x)?[0-9a-fA-F]{1,32}$/.test(row.ic_hex)) return null;
  try { return BigInt('0x' + row.ic_hex.replace(/^0x/, '')); }
  catch { return null; }
}

// branch_target {offset, scale, offset_when?}: target = signed(field) * scale + offset. offset_when clauses
// {bit, bit_equals?=1} are ANDed and [] means always, mirroring regen-rs `conditional_holds`. Nothing here
// decodes: the text comes from /api/decode. Rust reads `bit` with as_u64(), so only a non-negative integer
// below 128 is a bit clause (Rust's `as u32` would wrap larger ones).
function branchClauseBit(c) {
  if (!c || !Number.isSafeInteger(c.bit) || c.bit < 0 || c.bit >= 128) { return null; }
  return c.bit;
}

// Mirrors Rust: a missing key, "0", a negative or a fractional value all become 1 (as_u64 yields None).
// `BigInt(c.bit_equals)` once read "0" as 0 and threw on 0.5.
function branchClauseWant(c) {
  const raw = c ? c.bit_equals : undefined;
  return (Number.isSafeInteger(raw) && raw >= 0) ? BigInt(raw) : 1n;
}

function branchWhenModelled(when) { return Array.isArray(when) && when.every(c => branchClauseBit(c) !== null); }

function branchOffsetWhenState(bt, ic) {
  if (!bt || bt.offset_when == null) return 'always';
  const when = bt.offset_when;
  if (!branchWhenModelled(when)) return 'unknown';
  if (!when.length) return 'active';
  if (typeof ic !== 'bigint') return 'unknown';
  for (const c of when) { if (((ic >> BigInt(branchClauseBit(c))) & 1n) !== branchClauseWant(c)) { return 'inactive'; } }
  return 'active';
}

function branchWhenText(when) {
  // Only an empty array means always: a non-array does not (Rust returns false).
  if (Array.isArray(when) && !when.length) return 'always';
  if (!Array.isArray(when)) return 'a malformed condition';
  return when.map(c => (branchClauseBit(c) !== null) ? `bit ${c.bit} = ${branchClauseWant(c)}` : 'an unmodelled condition').join(' and ');
}

function branchTargetLawText(bt) {
  if (!bt) return '';
  const scale = Number(bt.scale ?? 1);
  const offset = Number(bt.offset ?? 0);
  const term = scale === 1 ? 'signed(field)' : `signed(field) × ${scale}`;
  const bias = offset ? ` + ${offset} (0x${Math.abs(offset).toString(16)})` : '';
  if (bt.offset_when == null) return `target = ${term}${bias}`;
  return `target = ${term}${bias} when ${branchWhenText(bt.offset_when)}` + `; target = ${term} otherwise`;
}

function branchTargetTip(bt, ic) {
  const law = branchTargetLawText(bt);
  const state_ = branchOffsetWhenState(bt, ic);
  const offset = Number(bt.offset ?? 0);
  if (state_ === 'always') return `PC-relative · ${law}`;
  if (state_ === 'active') { return `PC-relative · ${law} · condition HOLDS for these bits` + ` — the ${offset} bias applies`; }
  if (state_ === 'inactive') { return `PC-relative · ${law} · condition does NOT hold for these bits` + ` — no bias applies`; }
  return `PC-relative · ${law} · condition form not modelled by the viewer` + ` — see the live decode for the printed target`;
}

// A flag bit's painted identity depends on the compatibility record, which lands after the first paint,
// so every flag region is re-derived in place.
function refreshFlagRegionsIn(v, regions) {
  for (const f of v.flags || []) {
    const r = regions[f.bit];
    if (!r?.meta?.flag || r.groupKey !== `flag-${f.bit}`) continue;
    const rec = flagCompatFor(v.key, f.bit);
    r.meta.flagCompat = rec;
    if (rec?.status === 'opcode-routing') {
      r.kind = 'routing';
      r.label = `${f.name}·route`;
    } else if (rec?.status === 'unmodeled-structural') {
      r.kind = 'structural';
      r.label = `${f.name}·struct`;
    } else {
      r.kind = r.meta.flagBaseKind;
      r.label = r.meta.flagBaseLabel;
    }
  }
}

function modifierFieldLabel(g) {
  if (g.role && !/^(?:tangle|modi|mg)(?:_|$)/.test(g.role)) return g.role;
  const tokens = [...new Set(Object.values(g.values || {}).flatMap(value =>
    String(value || '').split('.').filter(t => /^[A-Z][A-Z0-9_]*$/.test(t) && !/^(INVALID|UNKNOWN)/.test(t))))];
  return tokens.length && tokens.length <= 3 ? tokens.join(' / ') : 'Modifier bits';
}

// The form the word gives an address with a form bit (regen-rs decoder/operand.rs): desc[UR][R+I], or the plain one,
// with the descriptor's UR in it where the schema says so.
function addressForm(o, ic) {
  const { bit, desc_value: desc = 1 } = o.desc_mode_bit, as = o.direct_bank_as_ur;
  if (Number((ic >> BigInt(bit)) & 1n) === desc) return 'desc[UR][R+I]';
  const ur = as === false ? 'inactive' : branchOffsetWhenState({ offset_when: Array.isArray(as) ? as : null }, ic);
  return { inactive: '[R+I]', unknown: o.kind }[ur] || '[R+UR+I]';
}
// The operands it can speak for: the form is that bit's alone, and the descriptor's UR is the one UR and always there.
function addressHasFormBit(o) {
  const ur = (o.sub_operands || []).filter(s => ['ur_bank', 'bank', 'ur_addr'].includes(s.role));
  return Number.isInteger(o.desc_mode_bit?.bit) && o.kind === 'desc[UR][RI]' && !o.desc_mode_when && !o.direct_address
    && ur.length === 1 && ur[0].role === 'ur_bank' && !Object.keys(ur[0]).some(k => k.startsWith('emit'));
}
function nameAddressForms(regions, ic) {
  for (const r of regions) if (r.addressOf) r.label = `[${r.addressOf.index}] ${addressForm(r.addressOf, ic)}${r.labelTail}`;
}

function buildBitRegions(v) {
  const regions = new Array(BIT_WIDTH).fill(null).map((_, b) => ({
    kind: 'reserved',
    label: '',
    fieldStart: b,
    fieldLen: 1,
    groupKey: `reserved-${b}`,
  }));
  const annotate = (start, len, kind, label, groupKey, meta) => {
    for (let b = start; b < start + len; b++) {
      const prev = regions[b];
      const next = {
        kind,
        label,
        fieldStart: start,
        fieldLen: len,
        groupKey: groupKey || `${kind}-${start}-${len}`,
        meta: meta || null,
      };
      // Overlapping windows (MUFU/conversion family): paint order arbitrates ownership, but every co-claimant
      // is recorded so tooltips name both and the field editor context-gates the non-owner.
      if (prev && prev.kind !== 'reserved' && prev.groupKey !== next.groupKey) {
        const claims = (prev.sharedWith || []).concat(
          [{ groupKey: prev.groupKey, label: prev.label, kind: prev.kind }]);
        next.sharedWith = claims.filter((c, i) =>
          claims.findIndex(x => x.groupKey === c.groupKey) === i);
      }
      regions[b] = next;
    }
  };

  for (const p of v.opcode_parts || []) { annotate(p.start, p.len, 'opcode', 'opcode', `opcode-${p.start}`); }
  if (v.predicate) annotate(v.predicate.start, v.predicate.len, 'predicate', 'predicate', 'predicate', { predicate: true });
  for (const o of (v.operands || [])) {
    const cls = `op${Math.min(o.index, 4)}`;
    // Brackets mark the operand slot: R1 would look like a register value even when the field encodes R16.
    const operandLabel = `[${o.index}] ${o.kind || 'operand'}`;
    const derivedSentinels = derivedSentinelsForOperand(v, o);
    const operandMeta = { operandKind: o.kind, derivedSentinels,
                          branchTarget: o.branch_target || null };
    // Learned composite sub-fields colour the bits the way the operand decodes (bank, addr).
    if (o.sub_operands && o.sub_operands.length) {
      for (const sub of o.sub_operands) {
        const label = `${operandLabel}·${sub.role}`;
        for (const [start, len] of (sub.bits || [])) {
          annotate(start, len, cls, label,
                   `op-${o.index}-${sub.role}-${start}`,
                   { operandKind: sub.kind, subRole: sub.role, derivedSentinels });
        }
      }
    } else {
      const opLabel = o.branch_target ? `${operandLabel}·target` : operandLabel;
      for (const [start, len] of (o.bits || [])) {
        annotate(start, len, cls, opLabel,
                 `op-${o.index}-${start}`, operandMeta);
      }
    }
    // Operand-internal selector bits are not in a modifier group, so they painted as anonymous bits:
    // `desc_mode_bit` picks the descriptor form, an emit_bit_set/emit_bit_clear pair the address width.
    const dmb = o.desc_mode_bit;
    if (dmb && Number.isInteger(dmb.bit)) {
      const on = dmb.desc_value == null ? 1 : Number(dmb.desc_value);
      const values = {}; values[String(on)] = 'desc'; values[String(1 - on)] = '';
      annotate(dmb.bit, 1, cls, `${operandLabel}·desc`,
               `opdesc-${o.index}-${dmb.bit}`,
               { values, role: 'desc', selectorNote:
                 'address form: desc[UR][…] (memory descriptor) vs the plain form — the schema models this inside the operand' });
    }
    if (o.sub_operands && o.sub_operands.length) {
      const byBit = new Map();
      for (const sub of o.sub_operands) {
        const setB = sub.emit_bit_set, clrB = sub.emit_bit_clear;
        const b = Number.isInteger(setB) ? setB : Number.isInteger(clrB) ? clrB : null;
        if (b === null) continue;
        let e = byBit.get(b);
        if (!e) { e = { role: sub.role, values: {} }; byBit.set(b, e); }
        const name = (sub.constant_post || []).join('.') || (sub.kind || '');
        e.values[Number.isInteger(setB) ? '1' : '0'] = name;
      }
      for (const [b, e] of byBit) {
        if (Object.keys(e.values).length < 2) continue;
        if (regions[b] && regions[b].kind !== 'reserved') continue;
        annotate(b, 1, cls, `${operandLabel}·${e.role || 'form'}`,
                 `opsel-${o.index}-${b}`,
                 { values: e.values, role: e.role || 'form', selectorNote:
                   'sub-operand form selector — the schema models this inside the operand' });
      }
    }
    if (addressHasFormBit(o)) for (const r of regions) if (r.label.startsWith(operandLabel)) Object.assign(r, { addressOf: o, labelTail: r.label.slice(operandLabel.length) });
    if (o.modifier_group) {
      const g = o.modifier_group;
      const label = `${modifierFieldLabel(g)}·op${o.index}`;
      const baseMeta = {
        values: g.values, role: g.role,
        valueStatus: g.value_status, valueSeen: g.value_seen,
        valueSeenSibling: siblingSeenFor(v, g),
      };
      if (Array.isArray(g.bits) && g.bits.length) {
        // One groupKey on every segment, so the editor sees one row and hover lights all bits.
        const groupKey = `mg-${o.index}-c${g.bits[0][0]}`;
        for (const [st, ln] of g.bits) {
          annotate(st, ln, 'modgrp', label, groupKey,
                   { ...baseMeta, compoundBits: g.bits });
        }
      } else { annotate(g.start, g.len, 'modgrp', label, `mg-${o.index}-${g.start}`, baseMeta); }
    }
    // Per-operand post-modifier tokens (`R.F32x2`, `R.64`).
    for (const eg of (o.extra_modifier_groups || [])) {
      const label = `${modifierFieldLabel(eg)}·op${o.index}`;
      annotate(eg.start, eg.len, 'modgrp', label, `emg-${o.index}-${eg.start}`,
               { values: eg.values, role: eg.role,
                 valueStatus: eg.value_status, valueSeen: eg.value_seen,
                 valueSeenSibling: siblingSeenFor(v, eg) });
    }
    // The `name.opN` label separates src0's cNEG from src1's.
    for (const f of (o.flags || [])) {
      annotate(f.bit, 1, cls, `${f.name}·op${o.index}`,
               `flag-${o.index}-${f.bit}`,
               { flag: true, flagName: f.name, operandIndex: o.index,
                 flagStatus: f.status, flagSeen: f.seen });
    }
  }
  // Groups before flags, so a single-bit flag over a multi-bit group wins the cell.
  for (const g of (v.modifier_groups || [])) {
    // A top-level group inside an operand window is a sentinel interpretation (IMAD R1==RZ -> .MOV).
    if (operandContainingGroup(v, g)) continue;
    const owner = g.semantic_owner_op;
    const role = g.role || 'modi';
    const isCompound = Array.isArray(g.bits) && g.bits.length;
    const cls = Number.isInteger(owner) ? `op${Math.min(owner, 4)}` : 'modgrp';
    const label = Number.isInteger(owner) ? `${modifierFieldLabel(g)}→op${owner}` : modifierFieldLabel(g);
    const meta = {
      values: g.values, role,
      valueStatus: g.value_status, valueSeen: g.value_seen,
      valueSeenSibling: siblingSeenFor(v, g),
    };
    if (Number.isInteger(owner)) meta.semanticOwner = owner;
    if (isCompound) {
      const groupKey = `mg-tl-c${g.bits[0][0]}`;
      meta.compoundBits = g.bits;
      for (const [st, ln] of g.bits) { annotate(st, ln, cls, label, groupKey, meta); }
    } else { annotate(g.start, g.len, cls, label, `mg-tl-${g.start}`, meta); }
  }
  // A semantic owner paints in the owner's colour as `name->opN`; ownerless flags stay neutral.
  for (const f of (v.flags || [])) {
    const owner = f.semantic_owner_op;
    const compat = flagCompatFor(v.key, f.bit);
    const flagMeta = { flag: true, flagName: f.name,
                       flagStatus: f.status, flagSeen: f.seen,
                       flagCompat: compat, variantKey: v.key, flagBit: f.bit };
    if (Number.isInteger(owner)) {
      flagMeta.semanticOwner = owner;
      const cls = `op${Math.min(owner, 4)}`;
      flagMeta.flagBaseKind = cls;
      flagMeta.flagBaseLabel = `${f.name}→op${owner}`;
      annotate(f.bit, 1, cls, `${f.name}→op${owner}`, `flag-${f.bit}`, flagMeta);
    } else {
      flagMeta.flagBaseKind = 'flag';
      flagMeta.flagBaseLabel = f.name;
      annotate(f.bit, 1, 'flag', f.name, `flag-${f.bit}`, flagMeta);
    }
  }
  refreshFlagRegionsIn(v, regions);
  for (const r of (v.reserved_bits || [])) {
    for (let b = r.start; b < r.start + r.len; b++) {
      if (regions[b].kind === 'reserved') {
        regions[b] = {
          kind: 'reserved',
          label: '',
          fieldStart: r.start,
          fieldLen: r.len,
          groupKey: `reserved-${r.start}-${r.len}`,
        };
      }
    }
  }
  const cc = state.schema?.control_code?.fields;
  if (cc) { for (const [name, [start, len]] of Object.entries(cc)) { annotate(start, len, 'ctrl', name, `ctrl-${name}`); } }
  for (let b = IC_BITS; b < BIT_WIDTH; b++) {
    if (regions[b].kind === 'reserved') {
      regions[b] = {
        kind: 'ctrl',
        label: 'ctrl',
        fieldStart: 105,
        fieldLen: 23,
        groupKey: 'ctrl',
      };
    }
  }
  // Ignored bits (probe_field_legality.py) leave nvdisasm's output unchanged when toggled.
  for (const b of (v.ignored_bits || [])) { if (regions[b]) regions[b].ignored = true; }
  return regions;
}

// ❐ Inline SASS: nvdisasm's text of the lab's bits as a KernelScope __sass__ line or block (inline_copy.js).
// nvdisasm is the oracle: when it rejects the bits the copy refuses; when our decode differs the popover
// says so and still copies nvdisasm's text.
const _labAtlasDocs = new Map();
function labAtlasDoc(arch, op) {
  const k = arch + '/' + op;
  if (!_labAtlasDocs.has(k)) {
    const p = fetchJson(`/api/atlas?arch=${encodeURIComponent(arch)}&op=${encodeURIComponent(op)}`, 30000)
      .catch(lifecycle.guard(e => { throw new Error(/: 503$/.test(e.message) ? 'the viewer is busy: try again in a moment' : e.message); }))
      .then(lifecycle.guard(d => { if (!d || !d.ok) throw new Error((d && d.error) || 'no atlas document'); return d; }));
    p.catch(lifecycle.guard(() => _labAtlasDocs.delete(k)));
    _labAtlasDocs.set(k, p);
    if (_labAtlasDocs.size > 16) _labAtlasDocs.delete(_labAtlasDocs.keys().next().value);
  }
  return _labAtlasDocs.get(k);
}
// One row's own register reading (/api/atlas_rw, sass-isa/atlas-rw@1); a failed ask is not kept.
const _labRowRws = new Map();
function labRowRw(arch, text) {
  const k = arch + '\u0000' + text;
  if (!_labRowRws.has(k)) {
    const p = fetchJson(`/api/atlas_rw?arch=${encodeURIComponent(arch)}&text=${encodeURIComponent(text)}`, 30000)
      .catch(lifecycle.guard(e => { throw new Error(/: 503$/.test(e.message) ? 'the viewer is busy: try again in a moment' : e.message); }));
    p.catch(lifecycle.guard(() => _labRowRws.delete(k)));
    _labRowRws.set(k, p);
    if (_labRowRws.size > 64) _labRowRws.delete(_labRowRws.keys().next().value);
  }
  return _labRowRws.get(k);
}
function toggleInlineCopyPop(btn, container, icOf) {
  const open = container.querySelector('.ic-pop');
  if (open) { const same = open._btn === btn; open._close(); if (same) return; }
  const IC = window.InlineCopy;
  const pop = document.createElement('div');
  pop.className = 'ic-pop';
  pop.setAttribute('role', 'dialog');
  pop.setAttribute('aria-label', 'Inline SASS');
  pop.tabIndex = -1;
  pop._btn = btn;
  const pref = (k, opts, d) => { const v = lsGet(k); return opts.includes(v) ? v : d; };
  const prefs = { regs: pref('atlas.copy.regs', ['binders', 'scratch', 'literal'], 'binders'),
    style: pref('atlas.copy.style', ['line', 'block'], 'line'), span: lsGet('lab.copy.span') === '1' };
  let seq = 0;
  const seg = (items, cur, set, label) => `<span class="ic-seg" role="group" aria-label="${label}">` + items.map(([k, t]) =>
    `<button type="button" data-k="${k}" data-set="${set}" class="${cur === k ? 'on' : ''}" aria-pressed="${cur === k}">${t}</button>`).join('') + '</span>';
  const paintWith = (res, notes, text) => {
    const ok = !!(res && res.ok);
    // A repaint replaces the controls: the one that had focus gets it back.
    const act = pop.contains(document.activeElement) ? document.activeElement : null;
    const refocus = act && act.dataset && act.dataset.set ? `.ic-seg button[data-set="${act.dataset.set}"][data-k="${act.dataset.k}"]`
      : act && act.closest && act.closest('.ic-span') ? '.ic-span input' : act ? '.ic-text' : null;
    pop.innerHTML = `
      <div class="ic-body"><pre class="ic-text${ok ? '' : ' refused'}" tabindex="0">${escapeHtml(ok ? res.text : (res && res.refused) || text || '')}</pre>
        <button type="button" class="btn-reset ic-copy"${ok ? '' : ' disabled'}>❐ Copy</button></div>
      <div class="ic-ctl">${seg([['binders', 'binders'], ['scratch', 'scratch'], ['literal', 'as written']], prefs.regs, 'regs', 'registers as')}
        ${seg([['line', 'line'], ['block', 'block']], prefs.style, 'style', 'copy a line or a block')}
        <label class="ic-span" title="Add the instruction's control word as a CUDA Explorer span {S.. Y W.. R.. B..}"><input type="checkbox"${prefs.span ? ' checked' : ''}> control span</label></div>
      ${notes.length ? `<ul class="ic-notes">${notes.map(n => `<li>${escapeHtml(n)}</li>`).join('')}</ul>` : ''}`;
    const pre = pop.querySelector('.ic-text');
    lifecycle.listen(pre, 'focus', () => { const r = document.createRange(); r.selectNodeContents(pre); const sel = getSelection(); sel.removeAllRanges(); sel.addRange(r); });
    const cp = pop.querySelector('.ic-copy');
    if (ok) lifecycle.listen(cp, 'click', () => copyWithFlash(cp, res.text, { ms: 900 }));
    pop.querySelectorAll('.ic-seg button').forEach(b => lifecycle.listen(b, 'click', () => {
      prefs[b.dataset.set] = b.dataset.k;
      lsSet(b.dataset.set === 'regs' ? 'atlas.copy.regs' : 'atlas.copy.style', b.dataset.k);
      paint();
    }));
    lifecycle.listen(pop.querySelector('.ic-span input'), 'change', e => { prefs.span = e.target.checked; lsSet('lab.copy.span', prefs.span ? '1' : '0'); paint(); });
    if (refocus) pop.querySelector(refocus)?.focus({ preventScroll: true });
  };
  const paint = async () => {
    if (!pop.isConnected) { close(); return; }
    const mine = ++seq;
    const hex = icOf().toString(16).padStart(32, '0');
    const st = container._settled;
    if (!IC) { paintWith(null, [], 'the formatter did not load (inline_copy.js)'); return; }
    if (!st || st.hex !== hex || container._decodePending) { paintWith(null, [], 'nvdisasm is decoding these bits…'); return; }
    // A shared studio keeps nvdisasm off: its sentence, not a claim that nvdisasm prints nothing.
    if (st.nvText == null) { paintWith(null, [], st.nvOff || `nvdisasm does not print these bits (${st.nvErr || 'no text'}): nothing to copy`); return; }
    const text = st.nvText.replace(/;\s*$/, '').trim();
    const lx = IC.lexLine(text);
    const op = lx.head.split('.')[0];
    const arch = state.arch || state.archPrimary;
    let doc;
    try { doc = await labAtlasDoc(arch, op);
  if (!lifecycle.alive) return; } catch (e) {
  if (!lifecycle.alive) return; if (mine === seq) paintWith(null, [], `no atlas document for ${op}: ${e.message}`); return; }
    if (mine !== seq || !pop.isConnected) return;
    let form = st.vk && doc.forms.find(f => f.vk === st.vk && !IC.hostFromLine(doc, f.vk, text).unplaced.length);
    if (!form) form = doc.forms.find(f => { const h = IC.hostFromLine(doc, f.vk, text); return h && !h.unplaced.length; });
    if (!form) { paintWith(null, [], `nvdisasm's operands fit no form of the ${op} atlas: copy the text as it is`); return; }
    const host = IC.hostFromLine(doc, form.vk, text);
    const combo = doc.combos.find(c => c.head === lx.head);
    // nvdisasm printed this head from these bits: never a hypothesis.
    const pick = { head: lx.head, combo: combo ? combo.id : null, form: form.vk, host };
    // The row's own widths, never the form sample's (an operand modifier, a masked .256 load).
    const rowText = prefs.regs !== 'literal' && IC.rowText ? IC.rowText(doc, pick) : null;
    if (rowText) {
      paintWith(null, [], "reading this row's register widths from the viewer…");
      try { pick.rowRw = await labRowRw(arch, rowText);
  if (!lifecycle.alive) return; } catch (e) {
  if (!lifecycle.alive) return; pick.rowRw = { ok: false, error: e.message }; }
      if (mine !== seq || !pop.isConnected) return;
    }
    const res = IC.format(doc, pick,
      { regs: prefs.regs, style: prefs.style, control: prefs.span ? IC.controlOf(icOf()) : null });
    const notes = res.ok ? res.notes.slice() : [];
    if (st.ourText != null && st.ourText.replace(/;\s*$/, '').trim() !== text) notes.unshift('our schema decode differs: this is nvdisasm\'s text');
    paintWith(res, notes, text);
  };
  const onDoc = e => {
    if (!pop.isConnected) { close(); return; }
    if (!pop.contains(e.target) && !btn.contains(e.target)) close();
  };
  // Wherever focus sits: a repaint can drop it to the page.
  const onKey = e => {
    if (e.key !== 'Escape' || !pop.isConnected) return;
    const inside = pop.contains(document.activeElement) || btn === document.activeElement
      || !document.activeElement || document.activeElement === document.body;
    if (!inside) return;
    e.stopPropagation();
    e.preventDefault();
    close();
    btn.focus();
  };
  const close = () => {
    pop.remove();
    lifecycle.unlisten(document, 'mousedown', onDoc, true);
    lifecycle.unlisten(document, 'keydown', onKey, true);
    btn.setAttribute('aria-expanded', 'false');
    if (container._inlinePopRefresh === paint) container._inlinePopRefresh = null;
  };
  pop._close = close;
  lifecycle.listen(document, 'mousedown', onDoc, true);
  lifecycle.listen(document, 'keydown', onKey, true);
  btn.setAttribute('aria-expanded', 'true');
  (btn.closest('.hex-actions') || btn.parentElement).append(pop);
  container._inlinePopRefresh = paint;
  paint().then(lifecycle.guard(() => { if (pop.isConnected) (pop.querySelector('.ic-text') || pop).focus({ preventScroll: true }); }));
}

export { HIDE_BAD_OPTS, bindFieldCombo, branchTargetLawText, branchTargetTip, buildBitRegions, nameAddressForms,
  certifiedWitnessIc, comboBuildFacets, comboCountText, comboDisplayToken, comboFacetApply,
  comboFacetChoices, comboFacetSelection, comboVisibleOptions, comboWantsCombo, refreshFlagRegionsIn,
  setHideBadOpts, toggleInlineCopyPop, witnessChannelNotice };
