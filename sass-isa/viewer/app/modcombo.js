// Modifier-combination search: the carrier solver, the token tray and its panel.
import { escapeHtml, isPlaceholderToken, lifecycle, lsGet, lsSet, offSentence, state } from './core.js';
import { buildOpHash, copyWithFlash, currentNavHash } from './nav.js';
import { displayArch } from './arch.js';
import { _isaFormsBandEl } from './isa.js';
import { loadIcIntoBitEditor } from './decode.js';

// Engine and contract: tools/modcombo.py; the carrier walk mirrors decoder.rs. The support search runs
// over state.schema; only the example leg calls the server. tests/js_modcombo_logic.mjs replays a recorded
// `modcombo.py query --json`. Clean-only is a viewer filter, not a semantics change: no placeholder
// carrier value may be used and a variant with placeholder constants is dropped, so counts are a subset.
const MODCOMBO_SUPPRESSED_RE = /^(?:INVALID\d*|UNKNOWN\d*|\?.*)$/;
const MODCOMBO_PRE_MODIFIER_FLAGS = new Set(['cABS', 'cNEG', 'cNOT', 'cINV']);
const MODCOMBO_MAX_TOKENS = 12;
const MODCOMBO_MAX_TOKEN_LEN = 64;
const MODCOMBO_MAX_CHOICES_PER_SUBSET = 64;

function modcomboNormalize(text) {
  const out = [], seen = new Set();
  const src = String(text == null ? '' : text).slice(0, 4096).toUpperCase();
  for (const t of src.split(/[,.\s:]+/)) {
    if (t && !seen.has(t)) {
      seen.add(t); out.push(t);
      if (out.length > MODCOMBO_MAX_TOKENS) break;   // the caller refuses
    }
  }
  return out.sort();
}

function modcomboTextTokens(text) {
  const out = new Set();
  for (const m of String(text || '').matchAll(/[A-Za-z0-9_]+/g)) out.add(m[0].toUpperCase());
  return out;
}

// Only tokens in a modifier position (the mnemonic `ADD` must not confirm ADD). `?` is part of a token (`LEA.???0.X`).
function modcomboModifierTokens(text) {
  const out = new Set();
  // A decimal immediate is not a modifier (`FADD R0, 0.5` must not offer `5`); `R0.64` survives.
  const stripped = String(text || '').replace(/(^|[^A-Za-z0-9_.])[-+]?\d+\.\d+([eE][-+]?\d+)?/g, '$1 ');
  for (const m of stripped.matchAll(/\.([A-Za-z0-9_?]+)/g)) out.add(m[1].toUpperCase());
  return out;
}

// `compound` marks render identity: the value prints as its dotted parts and suppression applies to the
// whole name. A plain value drops suppressed components unless the group is `faithful`.
function modcomboValueTokens(name, faithful, compound, perComponent) {
  if (!name) return [];
  // Whole-name gate first (decoder.rs active_group_token): a non-faithful `???0.X` renders nothing, not `X`.
  if (!faithful && MODCOMBO_SUPPRESSED_RE.test(name)) return [];
  // Per-component suppression is instruction-only: operand paths push the name verbatim.
  if (compound || perComponent === false)
    return name.split('.').filter(Boolean).map(p => p.toUpperCase());
  const out = [];
  for (const part of name.split('.')) {
    if (!part) continue;
    if (!faithful && MODCOMBO_SUPPRESSED_RE.test(part)) continue;
    out.push(part.toUpperCase());
  }
  return out;
}

// isPlaceholderToken is the one predicate.
function modcomboChoiceIsClean(ch) {
  if (!ch || !ch.tokens) return true;
  for (const t of ch.tokens) if (isPlaceholderToken(t)) return false;
  return true;
}

function modcomboWindows(rec) {
  if (!rec) return [];
  if (Array.isArray(rec.bits) && rec.bits.length)
    return rec.bits.map(([s, l]) => [Number(s), Number(l)]);
  if (rec.start == null || rec.len == null) return [];
  return [[Number(rec.start), Number(rec.len)]];
}

function _mcGroupCarrier(g, label, where, perComponent) {
  const wins = modcomboWindows(g);
  if (!wins.length) return null;
  const faithful = !!g.faithful, compound = !!g.compound;
  const choices = [];
  const raws = Object.keys(g.values || {}).map(Number).sort((a, b) => a - b);
  for (const raw of raws) {
    const name = String((g.values || {})[String(raw)] ?? '');
    choices.push({ value: raw, name, tokens: modcomboValueTokens(name, faithful, compound, perComponent),
                   writes: [[wins, raw]], when: g.emit_when || null });
  }
  if (!choices.length) return null;
  const gid = g.role || g.id;
  return { kind: 'group', label: (gid == null || gid === '') ? label : `${label}:${gid}`,
           where, bits: wins, choices, verbatim: faithful || compound,
           note: g.emit_when ? 'emit_when-gated' : null };
}

function _mcFlagCarrier(f, where, operandLevel) {
  if (!f) return null;
    // Only the decoder's instruction flag loop honours status:"ignored"; only the operand loop knows selectors.
  if (!operandLevel && f.status === 'ignored') return null;
  if (operandLevel && f.bits && f.values) {
    const g = Object.assign({}, f);
    g.faithful = true;
    return _mcGroupCarrier(g, 'sel', where, false);
  }
  if (!f.name) return null;
  const wins = [[Number(f.bit == null ? 0 : f.bit), 1]];
  const on = [[wins, 1]];
  const gate = [];
  if (Number.isInteger(f.when_bit_set)) { on.push([[[Number(f.when_bit_set), 1]], 1]); gate.push(`bit ${f.when_bit_set} set`); }
  if (Number.isInteger(f.when_bit_clear)) { on.push([[[Number(f.when_bit_clear), 1]], 0]); gate.push(`bit ${f.when_bit_clear} clear`); }
  const punct = operandLevel && MODCOMBO_PRE_MODIFIER_FLAGS.has(String(f.name));
  const nm = String(f.name);
  const toks = punct ? [] : [...new Set([nm, ...(nm.includes('.') ? nm.split('.') : [])] .filter(Boolean).map(x => x.toUpperCase()))];
  return { kind: 'flag', label: `flag:${f.name}`, where, bits: wins, verbatim: true,
           note: punct ? 'renders as punctuation, not a dotted token' : (gate.length ? 'renders only when ' + gate.join(' and ') : null),
           choices: [{ value: 0, name: '', tokens: [], writes: [[wins, 0]], when: null },
                     { value: 1, name: nm, tokens: toks, writes: on, when: null }] };
}

// `.reuse` is the operand's reuse_bit and the variant's global gate; not a `flags` entry.
function _mcReuseCarrier(v, o, where) {
  const rb = o.reuse_bit;
  if (!Number.isInteger(rb)) return null;
  const wins = [[Number(rb), 1]];
  const on = [[wins, 1]];
  let note = null;
  if (Number.isInteger(v.reuse_gate_bit)) {
    on.push([[[Number(v.reuse_gate_bit), 1]], 1]);
    note = `also needs the variant reuse gate at bit ${v.reuse_gate_bit}`;
  }
  return { kind: 'flag', label: 'reuse', where, bits: wins, verbatim: true, note,
           choices: [{ value: 0, name: '', tokens: [], writes: [[wins, 0]], when: null },
                     { value: 1, name: 'reuse', tokens: ['REUSE'], writes: on, when: null }] };
}

// The six-carrier walk (tools/modcombo.py); a groups-only walk drops the flags leg.
function modcomboCarriers(v) {
  const out = [];
  const push = c => {
    if (!c) return;
    // Rescanning tens of thousands of values dominated a query.
    c.allTokens = new Set();
    for (const ch of c.choices) for (const t of ch.tokens) c.allTokens.add(t);
    out.push(c);
  };
  for (const g of v.modifier_groups || []) push(_mcGroupCarrier(g, 'grp', 'instruction'));
  for (const f of v.flags || []) push(_mcFlagCarrier(f, 'instruction', false));
  const consts = (v.constant_modifiers || []).map(String).filter(Boolean);
  if (consts.length) {
    const toks = [];
    for (const t of consts) {
      for (const part of (t.includes('.') ? [t, ...t.split('.')] : [t])) {
        const u = String(part).toUpperCase();
        if (u && !toks.includes(u)) toks.push(u);
      }
    }
    out.push({ kind: 'constant', label: 'constant_modifiers', where: 'instruction', bits: [],
               verbatim: true, note: null,
               choices: [{ value: null, name: consts.join('.'), tokens: toks, writes: [], when: null }] });
  }
  for (const cm of v.conditional_modifiers || []) {
    const tok = String(cm.token || '');
    if (!tok) continue;
    const toks = tok.split('.').filter(p => p && !MODCOMBO_SUPPRESSED_RE.test(p)).map(p => p.toUpperCase());
    if (!toks.length) continue;
    out.push({ kind: 'conditional', label: `cond:${tok}`, where: 'instruction', bits: [],
               verbatim: false, note: cm.role || 'conditional',
               choices: [{ value: null, name: tok, tokens: toks, writes: [], when: cm.when || null }] });
  }
  const constPost = (tok, where) => {
    const t = String(tok);
    const toks = [...new Set([t, ...(t.includes('.') ? t.split('.') : [])] .filter(Boolean).map(x => x.toUpperCase()))];
    return { kind: 'constant', label: `constant_post:${t}`, where, bits: [],
             verbatim: true, note: null,
             choices: [{ value: null, name: t, tokens: toks, writes: [], when: null }] };
  };
  for (const o of v.operands || []) {
    const where = `operand ${o.index}`;
    if (o.emit === 'never' && !o.emit_force_when) continue;
    push(_mcGroupCarrier(o.modifier_group || {}, 'opgrp', where, false));
    for (const g of o.extra_modifier_groups || []) push(_mcGroupCarrier(g, 'opgrp+', where, false));
    for (const f of o.flags || []) push(_mcFlagCarrier(f, where, true));
    push(_mcReuseCarrier(v, o, where));
    for (const t of o.constant_post || []) if (t) push(constPost(t, where));
    (o.sub_operands || []).forEach((sub, si) => {
      const sw = `sub ${o.index}.${si}`;
      push(_mcGroupCarrier(sub.modifier_group || {}, 'subgrp', sw, false));
      for (const g of sub.extra_modifier_groups || []) push(_mcGroupCarrier(g, 'subgrp+', sw, false));
      for (const f of sub.flags || []) push(_mcFlagCarrier(f, sw, true));
      for (const t of sub.constant_post || []) if (t) push(constPost(t, sw));
    });
  }
  return out;
}

let _modcomboIndexCache = { key: null, index: null };

// Opcode parts plus reserved bits: without them a token whose only encoding destroys the opcode read as supported.
function modcomboVariantPins(v) {
  const pins = [];
  const parts = v.opcode_parts || (v.opcode ? [v.opcode] : []);
  for (const p of parts) { if (p && p.value !== undefined && p.len) pins.push([[[Number(p.start || 0), Number(p.len)]], Number(p.value)]); }
  for (const rb of v.reserved_bits || []) {
    if (rb && rb.len) pins.push([[[Number(rb.start || 0), Number(rb.len)]], Number(rb.value || 0)]);
  }
  return pins;
}

function modcomboBuildIndex(variants) {
  const byToken = new Map(), carriers = new Map(), base = new Map(), byBase = new Map();
  const pins = new Map();
  for (const [vk, v] of Object.entries(variants || {})) {
    const cs = modcomboCarriers(v);
    carriers.set(vk, cs);
    pins.set(vk, modcomboVariantPins(v));
    const b = String(v.base_name || '');
    base.set(vk, b);
    if (!byBase.has(b.toUpperCase())) byBase.set(b.toUpperCase(), []);
    byBase.get(b.toUpperCase()).push(vk);
    for (const c of cs) for (const ch of c.choices) for (const t of ch.tokens) {
      if (!byToken.has(t)) byToken.set(t, new Set());
      byToken.get(t).add(vk);
    }
  }
  return { byToken, carriers, pins, base, byBase, variants: carriers.size };
}

function modcomboIndex() {
  const variants = state.schema?.variants || {};
  // The schema's own stamp: a variant count alone cannot notice a reload.
  const key = `${state.arch}|${Object.keys(variants).length}|`
    + `${state.schema?._meta?.schema_sha256 || state.schema?._meta?.producer || ''}`;
  if (_modcomboIndexCache.key === key && _modcomboIndexCache.index) return _modcomboIndexCache.index;
  const index = modcomboBuildIndex(variants);
  _modcomboIndexCache = { key, index };
  return index;
}

// Plain declarations, not arrow consts: the extractor pulls a `const` only up to the first semicolon.
function _mcWrite(ic, wins, value) {
  let off = 0n, v = BigInt(value), out = ic;
  for (const [st, ln] of wins) {
    const mask = ((1n << BigInt(ln)) - 1n);
    out = (out & ~(mask << BigInt(st))) | (((v >> off) & mask) << BigInt(st));
    off += BigInt(ln);
  }
  return out;
}
function _mcRead(ic, wins) {
  let out = 0n, off = 0n;
  for (const [st, ln] of wins) {
    out |= ((ic >> BigInt(st)) & ((1n << BigInt(ln)) - 1n)) << off;
    off += BigInt(ln);
  }
  return out;
}
function _mcReadbackOk(ic, picks, pins) {
  if (!picks.every(([, ch]) =>
        ch.writes.every(([wins, val]) => _mcRead(ic, wins) === BigInt(val)))) return false;
  return (pins || []).every(([wins, val]) => _mcRead(ic, wins) === BigInt(val));
}

// Exactly one choice per carrier (what makes E+STRONG+SYS+PRIVATE impossible) plus a read-back gate for shared bits.
function modcomboSolve(carriers, toks, allowConditional, pins, cleanOnly) {
  if (allowConditional === undefined) allowConditional = true;
  if (cleanOnly === undefined) cleanOnly = false;
  pins = pins || [];
  const want = new Set(toks);
  if (!want.size) return null;
  let pinned = 0n;
  for (const [wins, val] of pins) pinned = _mcWrite(pinned, wins, val);
  const free = [], conditional = [];
  let remaining = new Set(want);
  for (const c of carriers) {
    if (c.kind !== 'constant') continue;
    const ch = c.choices[0];
    // A constant always prints, so under clean-only a dirty constant drops the whole variant.
    if (cleanOnly && !modcomboChoiceIsClean(ch)) return null;
    if (ch.tokens.some(t => want.has(t))) {
      free.push([c, ch]);
      for (const t of ch.tokens) remaining.delete(t);
    }
  }
  if (remaining.size && allowConditional) {
    for (const c of carriers) {
      if (c.kind !== 'conditional') continue;
      const ch = c.choices[0];
      if (cleanOnly && !modcomboChoiceIsClean(ch)) continue;
      if (ch.tokens.some(t => remaining.has(t))) {
        conditional.push([c, ch]);
        for (const t of ch.tokens) remaining.delete(t);
      }
    }
  }
  const finish = picks => {
    const supplies = new Map(), extra = new Set();
    for (const [c, ch] of [...free, ...conditional, ...picks]) {
      for (const t of ch.tokens) {
        if (want.has(t)) { if (!supplies.has(t)) supplies.set(t, c.label); }
        else extra.add(t);
      }
    }
    if (supplies.size !== want.size) return null;
    return { picks, free, conditional, supplies, extra: [...extra].sort() };
  };
  if (!remaining.size) return finish([]);

  const cand = [];
  for (const c of carriers) {
    if (c.kind === 'constant' || c.kind === 'conditional') continue;
    if (c.allTokens && ![...remaining].some(t => c.allTokens.has(t))) continue;
    const bySub = new Map();
    for (const ch of c.choices) {
      if (cleanOnly && !modcomboChoiceIsClean(ch)) continue;
      // Python groups useful subsets as a set, so `X.X` must not out-rank `X`.
      const sub = [...new Set(ch.tokens.filter(t => remaining.has(t)))].sort();
      if (!sub.length) continue;
      const k = sub.join('.');
      if (!bySub.has(k)) bySub.set(k, { sub, choices: [] });
      bySub.get(k).choices.push(ch);
    }
    if (!bySub.size) continue;
    const subs = [...bySub.values()].sort((a, b) =>
      (b.sub.length - a.sub.length) || (a.sub.join('.') < b.sub.join('.') ? -1 : 1));
    for (const s of subs)
      s.choices = s.choices.sort((a, b) => (a.tokens.length - b.tokens.length)
        || ((a.value || 0) - (b.value || 0))).slice(0, MODCOMBO_MAX_CHOICES_PER_SUBSET);
    cand.push([c, subs]);
  }
  if (!cand.length) return null;
  const suffix = new Array(cand.length + 1);
  suffix[cand.length] = new Set();
  for (let i = cand.length - 1; i >= 0; i--) {
    const acc = new Set(suffix[i + 1]);
    for (const s of cand[i][1]) for (const t of s.sub) acc.add(t);
    suffix[i] = acc;
  }
  const picks = [];
  const dfs = (i, left, ic) => {
    if (!left.size) return true;
    if (i >= cand.length) return false;
    for (const t of left) if (!suffix[i].has(t)) return false;
    const [c, subs] = cand[i];
    for (const s of subs) {
      if (!s.sub.some(t => left.has(t))) continue;
      for (const ch of s.choices) {
        let nic = ic;
        for (const [wins, val] of ch.writes) nic = _mcWrite(nic, wins, val);
        picks.push([c, ch]);
        const next = new Set([...left].filter(t => !s.sub.includes(t)));
        if (_mcReadbackOk(nic, picks, pins) && dfs(i + 1, next, nic)) return true;
        picks.pop();
      }
    }
    return dfs(i + 1, left, ic);
  };
  if (!dfs(0, remaining, pinned)) {
    if (allowConditional && conditional.length) return modcomboSolve(carriers, toks, false, pins, cleanOnly);
    return null;
  }
  return finish(picks.slice());
}

function modcomboAssignmentRows(a) {
  const rows = [];
  for (const [c, ch] of [...a.free, ...a.picks, ...a.conditional]) {
    const row = { carrier: c.kind, label: c.label, where: c.where, bits: c.bits,
                  raw: ch.value, name: ch.name,
                  supplies: [...new Set(ch.tokens.filter(t => a.supplies.has(t)))].sort() };
    if (c.note) row.note = c.note;              // Python omits these when absent
    if (ch.when !== null && ch.when !== undefined) row.when = ch.when;
    rows.push(row);
  }
  return rows;
}

function modcomboQuery(mods, opts) {
  opts = opts || {};
  const toks = modcomboNormalize(Array.isArray(mods) ? mods.join(',') : mods);
  if (!toks.length) return { ok: false, error: 'no modifier tokens given', mods: toks };
  if (toks.length > MODCOMBO_MAX_TOKENS)
    return { ok: false, error: `${toks.length} tokens requested; at most ${MODCOMBO_MAX_TOKENS}`, mods: toks };
  const over = toks.find(t => t.length > MODCOMBO_MAX_TOKEN_LEN);
  if (over) return { ok: false, error: `token ${over.slice(0, 16)}… is too long`, mods: toks };
  const idx = opts.index || modcomboIndex();
  let cand;
  if (opts.vk) cand = idx.carriers.has(opts.vk) ? [opts.vk] : [];
  else {
    const sets = toks.map(t => idx.byToken.get(t));
    if (sets.some(s => !s || !s.size)) cand = [];
    else {
      let acc = new Set(sets.reduce((a, b) => (a.size <= b.size ? a : b)));
      for (const s of sets) acc = new Set([...acc].filter(v => s.has(v)));
      cand = [...acc];
      if (opts.mnemonic) {
        const keep = new Set(idx.byBase.get(String(opts.mnemonic).toUpperCase()) || []);
        cand = cand.filter(v => keep.has(v));
      }
    }
    cand.sort();
  }
  // The parity fixture replays with no opts, so the engine default stays off.
  const cleanOnly = !!opts.cleanOnly;
  const hits = [];
  for (const vk of cand) {
    // A clobbering assignment is still an answer, flagged: a veto would be a silent under-claim.
    const pins = (idx.pins && idx.pins.get(vk)) || [];
    let a = modcomboSolve(idx.carriers.get(vk), toks, true, pins, cleanOnly);
    let clobbers = false;
    if (!a && pins.length) {
      a = modcomboSolve(idx.carriers.get(vk), toks, true, [], cleanOnly);
      clobbers = !!a;
    }
    if (!a) continue;
    const asg = { rows: modcomboAssignmentRows(a), extra_tokens: a.extra };
    if (clobbers) asg.clobbers_variant_identity = true;
    hits.push({ vk, base: idx.base.get(vk) || '', verdict: 'schema-only',
                assignment: asg });
  }
  hits.sort((x, y) => (x.base < y.base ? -1 : x.base > y.base ? 1 : (x.vk < y.vk ? -1 : 1)));
  const scope = opts.vk ? 1 : opts.mnemonic ? (idx.byBase.get(String(opts.mnemonic).toUpperCase()) || []).length : idx.variants;
  return { ok: true, mods: toks, hits, clean_only: cleanOnly,
           counts: { candidates_prefiltered: cand.length, schema_supported: hits.length,
                     scope_variants: scope } };
}

// A zero must name its cause: a carrier that names several requested tokens but prints only one.
function modcomboExplainUnsat(mods, opts) {
  opts = opts || {};
  const toks = modcomboNormalize(Array.isArray(mods) ? mods.join(',') : mods);
  const idx = opts.index || modcomboIndex();
  const perToken = {};
  const unknown = [];
  for (const t of toks) {
    const n = modcomboQuery([t], opts).counts?.schema_supported || 0;
    perToken[t] = n;
    if (!n) unknown.push(t);
  }
  const scopeVks = opts.vk ? [opts.vk]
    : opts.mnemonic ? (idx.byBase.get(String(opts.mnemonic).toUpperCase()) || []) : [...idx.carriers.keys()];
  const seen = new Map(), blocking = [];
  const want = new Set(toks);
  const cleanOnly = !!opts.cleanOnly;
  for (const vk of scopeVks) {
    for (const c of idx.carriers.get(vk) || []) {
      // Re-counted over clean values so the evidence names usable choices.
      let named = new Set();
      for (const t of (c.allTokens || [])) if (want.has(t)) named.add(t);
      if (named.size < 2) continue;
      const choices = cleanOnly ? c.choices.filter(modcomboChoiceIsClean) : c.choices;
      if (cleanOnly) {
        const cn = new Set();
        for (const ch of choices) for (const t of ch.tokens) if (want.has(t)) cn.add(t);
        named = cn;
        if (named.size < 2) continue;
      }
      const vals = [];
      let best = 0;
      for (const ch of choices) {
        const n = ch.tokens.filter(t => want.has(t)).length;
        if (n > best) best = n;
        if (n && ch.name && !vals.includes(ch.name)) vals.push(ch.name);
      }
      if (best >= named.size) continue;
      const key = `${JSON.stringify(c.bits)}|${[...named].sort().join('.')}|${vals.join('|')}`;
      if (seen.has(key)) { const p = seen.get(key); if (!p.also_labelled.includes(c.label)) p.also_labelled.push(c.label); continue; }
      const row = { label: c.label, kind: c.kind, where: c.where, bits: c.bits, example_vk: vk,
                    names: [...named].sort(), max_jointly_named: best,
                    values_naming_them: vals.slice(0, 24), values_total: new Set(choices.map(x => x.name).filter(Boolean)).size,
                    also_labelled: [] };
      seen.set(key, row);
      blocking.push(row);
    }
  }
  blocking.sort((a, b) => (b.names.length - a.names.length) || (a.values_total - b.values_total) || (a.label < b.label ? -1 : 1));
  const largest = [];
  if (!unknown.length && toks.length > 1) {
    for (let drop = 1; drop <= 2 && drop < toks.length && !largest.length; drop++) {
      const combos = [];
      const build = (start, cur) => {
        if (cur.length === toks.length - drop) { combos.push(cur.slice()); return; }
        for (let i = start; i < toks.length; i++) { cur.push(toks[i]); build(i + 1, cur); cur.pop(); }
      };
      build(0, []);
      for (const sub of combos) {
        const n = modcomboQuery(sub, opts).counts?.schema_supported || 0;
        if (n) largest.push({ mods: sub, variants: n });
      }
      largest.sort((a, b) => b.variants - a.variants);
      largest.splice(5);
    }
  }
  return { mods: toks, per_token_variants: perToken, tokens_no_carrier_names: unknown,
           blocking_carriers: blocking.slice(0, 5), blocking_carriers_total: blocking.length,
           largest_supported_subsets: largest };
}

function modcomboTray() {
  if (!Array.isArray(state.modcomboTray)) state.modcomboTray = [];
  return state.modcomboTray;
}

// Read lazily: the query functions take explicit opts.cleanOnly and never reach for a global.
function modcomboCleanOnly() {
  if (typeof state.modcomboClean !== 'boolean') {
    state.modcomboClean = lsGet('modcomboCleanOnly') !== '0';
  }
  return state.modcomboClean;
}

function modcomboSetClean(on) {
  state.modcomboClean = !!on;
  lsSet('modcomboCleanOnly', state.modcomboClean ? '1' : '0');
  repaintModcombo();
}

function modcomboSetTray(tokens) {
  state.modcomboTray = modcomboNormalize((tokens || []).join(','));
  persistModcomboHash();
  repaintModcombo();
}

function modcomboAddToken(tok) {
  const t = modcomboNormalize(tok);
  if (!t.length) return;
  modcomboSetTray([...modcomboTray(), ...t]);
}

function persistModcomboHash() {
  try {
    const next = currentNavHash();
    if (next !== location.hash) history.replaceState(null, '', next);
  } catch { /* deep-link polish only */ }
}

function modcomboBitsLabel(bits) {
  if (!bits || !bits.length) return '';
  return '@[' + bits.map(([s, l]) => (l === 1 ? String(s) : `${s}:${l}`)).join(',') + ']';
}

function modcomboRowHtml(hit, showVk) {
  const asg = hit.assignment.rows.filter(r => r.supplies.length).map(r =>
    `<span class="modcombo-chip" title="${escapeHtml(r.carrier + ' · ' + r.where
      + (r.note ? ' · ' + r.note : ''))}">${escapeHtml(r.label)}<span class="modcombo-bits">${
      escapeHtml(modcomboBitsLabel(r.bits))}</span> = <code>${escapeHtml(r.name || '·')}</code> → ${
      escapeHtml(r.supplies.join('.'))}</span>`).join('');
  const extra = hit.assignment.extra_tokens?.length
    ? `<span class="modcombo-extra" title="Also printed by this assignment. Support means the tokens you asked for are all present, not that nothing else is.">+ ${escapeHtml(hit.assignment.extra_tokens.join('.'))}</span>` : '';
  const link = showVk ? `<a class="modcombo-vk" href="${buildOpHash(hit.base, hit.vk)}">${escapeHtml(hit.vk)}</a>` : '';
  return `<div class="modcombo-row" data-vk="${escapeHtml(hit.vk)}">${link}${asg}${extra}`
    + (state.referenceOnly ? "" : `<button type="button" class="ptx-toolbar-btn modcombo-synth" data-vk="${escapeHtml(hit.vk)}" data-base="${escapeHtml(hit.base || '')}"
        title="Build an encoding of this variant that prints the combination, route it back, and disassemble the bytes with nvdisasm">synthesize + verify</button>`)
    + `<div class="modcombo-synth-out"></div></div>`;
}

function modcomboPanelBody(scope) {
  const tray = modcomboTray();
  if (!tray.length) {
    return `<div class="modcombo-empty">Type tokens below or use <b>＋</b> in the Modifier Catalog to find combinations the schema supports. Schema support does not establish hardware legality.</div>`;
  }
  const idx = modcomboIndex();
  const res = modcomboQuery(tray, Object.assign({ index: idx }, scope));
  if (!res.ok) return `<div class="modcombo-refused">${escapeHtml(res.error)}</div>`;
  const c = res.counts;
  const scopeName = scope.vk ? `variant ${scope.vk}` : scope.mnemonic ? `${scope.mnemonic} variants` : `${displayArch(state.arch)} variants`;
  if (!res.hits.length) {
    // A clean-only zero over a non-zero dirty answer is not "impossible": name the tick that hides it.
    if (scope.cleanOnly) {
      const dirty = modcomboQuery(tray, Object.assign({ index: idx }, scope, { cleanOnly: false }));
      if (dirty.ok && dirty.hits.length) {
        const n = dirty.hits.length;
        return `<div class="modcombo-zero"><b>0 of ${c.scope_variants} ${escapeHtml(scopeName)}</b> can emit <code>${escapeHtml(tray.join('.'))}</code> CLEANLY.`
          + `<div class="modcombo-note">${n} variant${n === 1 ? '' : 's'} can emit this only alongside ???/INVALID tokens — untick <b>clean only</b> to see them.`
          + ` <button type="button" class="ptx-toolbar-btn modcombo-show-dirty">show them anyway</button></div>` + `</div>`;
      }
    }
    const u = modcomboExplainUnsat(tray, Object.assign({ index: idx }, scope));
    const blockers = u.blocking_carriers.map(b =>
      `<li><code>${escapeHtml(b.label)}</code>${escapeHtml(modcomboBitsLabel(b.bits))} names ${escapeHtml(b.names.join('+'))}, but exactly one of its ${b.values_total} values may be emitted and none names more than ${b.max_jointly_named}: ${b.values_naming_them.map(v => `<code>${escapeHtml(v)}</code>`).join(', ')}</li>`).join('');
    const subs = u.largest_supported_subsets.map(s =>
      `<button type="button" class="ptx-toolbar-btn modcombo-sub" data-mods="${escapeHtml(s.mods.join('.'))}">${escapeHtml(s.mods.join('.'))} (${s.variants})</button>`).join(' ');
    return `<div class="modcombo-zero"><b>0 of ${c.scope_variants} ${escapeHtml(scopeName)}</b> can emit ${escapeHtml(tray.join('.'))} — and that is an ANSWER, not a miss:`
      + (u.tokens_no_carrier_names.length
        ? `<div class="modcombo-note">No carrier on this SM names ${escapeHtml(u.tokens_no_carrier_names.join(', '))} at all.</div>` : '')
      + (blockers ? `<ul class="modcombo-blockers">${blockers}</ul>` : '')
      + (subs ? `<div class="modcombo-note">Largest supported sub-combinations: ${subs}</div>` : '') + `</div>`;
  }
  const rows = res.hits.slice(0, 60).map(h => modcomboRowHtml(h, !scope.vk)).join('');
  const more = res.hits.length > 60 ? `<div class="modcombo-note">showing 60 of ${res.hits.length}</div>` : '';
  const modeNote = scope.cleanOnly
    ? ` <span class="modcombo-note-inline" title="Assignments that would also print a reserved or underived token (???0, INVALID7, UNKNOWN2) are left out, so this count is a subset of the unfiltered one">clean only — ???/INVALID assignments excluded</span>`
    : ` <span class="modcombo-note-inline">including ???/INVALID assignments</span>`;
  return `<div class="modcombo-head"><b>${res.hits.length} of ${c.scope_variants}</b> ${escapeHtml(scopeName)} can emit <code>${escapeHtml(tray.join('.'))}</code>`
    + ` <span class="modcombo-note-inline">${state.referenceOnly ? 'Schema matches. Open the full viewer to check an encoding.' : 'Use a row to check its encoding.'}</span>${modeNote}</div>` + rows + more;
}

function modcomboTrayHtml() {
  const tray = modcomboTray();
  const chips = tray.map(t =>
    `<span class="modcombo-token">${escapeHtml(t)}<button type="button" class="modcombo-del" data-tok="${escapeHtml(t)}" aria-label="Remove ${escapeHtml(t)}">×</button></span>`).join('');
  return `<div class="modcombo-tray">${chips}` + `<input type="text" class="modcombo-input" placeholder="E.128.STRONG.SYS" size="18">`
    + `<button type="button" class="ptx-toolbar-btn modcombo-add">add</button>`
    + (tray.length ? `<button type="button" class="ptx-toolbar-btn modcombo-clear">clear</button>` : '') + `</div>`;
}

function renderModcomboPanel(op, vkey) {
  return `<div class="section-group" id="modcomboGroup" data-collapse-key="modcombo">
    <div class="section-group-head"><h3 title="Answered from the schema's carrier tables, so it covers combinations no compiler ever emitted. Each row shows which carrier supplies which token at which bit window.">Modifier combinations <span class="sec-sub">which variants can emit these together</span></h3></div>
    <div class="section-group-body">
      <div class="modcombo-panel" data-op="${escapeHtml(op.name)}" data-vk="${escapeHtml(vkey || '')}">
        ${modcomboTrayHtml()}
        <div class="modcombo-scope">
          <label><input type="radio" name="modcomboScope" value="vk"${state.modcomboScope === 'vk' ? ' checked' : ''}> this variant</label>
          <label><input type="radio" name="modcomboScope" value="op"${state.modcomboScope !== 'vk' && state.modcomboScope !== 'all' ? ' checked' : ''}> all ${escapeHtml(op.name)} variants</label>
          <label><input type="radio" name="modcomboScope" value="all"${state.modcomboScope === 'all' ? ' checked' : ''}> every opcode</label>
          <label class="modcombo-clean" title="Use only carrier values that print real ISA tokens. A value like BF16.???0.UNPACK_B is refused both as the supplier of a token you asked for and as an extra token beside it.">
            <input type="checkbox" class="modcombo-clean-cb"${modcomboCleanOnly() ? ' checked' : ''}> clean only (no ???/INVALID)</label>
        </div>
        <div class="modcombo-hint">Reserved combinations — the ones that exist only beside a ???/INVALID token — stay hidden while <b>clean only</b> is ticked.</div>
        <div class="modcombo-out">${modcomboPanelBody(modcomboScopeOf(op, vkey))}</div>
      </div>
    </div>
  </div>`;
}

function modcomboScopeOf(op, vkey) {
  const cleanOnly = modcomboCleanOnly();
  if (state.modcomboScope === 'vk' && vkey) return { vk: vkey, cleanOnly };
  if (state.modcomboScope === 'all') return { cleanOnly };
  return { mnemonic: op?.name || undefined, cleanOnly };
}

function repaintModcombo() {
  document.querySelectorAll('.modcombo-panel').forEach(panel => {
    const op = { name: panel.dataset.op };
    const out = panel.querySelector('.modcombo-out');
    const trayHost = panel.querySelector('.modcombo-tray');
    if (trayHost) {
      const wrap = document.createElement('div');
      wrap.innerHTML = modcomboTrayHtml();
      trayHost.replaceWith(wrap.firstChild);
    }
    if (out) out.innerHTML = modcomboPanelBody(modcomboScopeOf(op, panel.dataset.vk || null));
    bindModcomboPanel(panel);
  });
  // The tick lives in chrome this repaint does not rebuild.
  const clean = modcomboCleanOnly();
  document.querySelectorAll('.modcombo-clean-cb').forEach(cb => { if (cb.checked !== clean) cb.checked = clean; });
  const band = document.getElementById('isaComboOut');
  if (band) band.innerHTML = modcomboPanelBody({ cleanOnly: clean });
  if (band) bindModcomboPanel(band.closest('#isaComboBand') || band);
}

function bindModcomboPanel(root) {
  if (!root || root.dataset.mcBound === '1') { if (root) root.dataset.mcBound = '1'; }
  root.dataset.mcBound = '1';
  const on = (sel, ev, fn) => root.querySelectorAll(sel).forEach(el => {
    if (el.dataset.mcOn === ev) return;
    el.dataset.mcOn = ev;
    lifecycle.listen(el, ev, fn);
  });
  on('.modcombo-del', 'click', e => {
    const tok = e.currentTarget.dataset.tok;
    modcomboSetTray(modcomboTray().filter(t => t !== tok));
  });
  on('.modcombo-clear', 'click', () => modcomboSetTray([]));
  on('.modcombo-add', 'click', e => {
    const input = e.currentTarget.parentNode.querySelector('.modcombo-input');
    if (input && input.value.trim()) { modcomboAddToken(input.value); input.value = ''; }
  });
  on('.modcombo-input', 'keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); modcomboAddToken(e.currentTarget.value); e.currentTarget.value = ''; }
  });
  on('.modcombo-sub', 'click', e => modcomboSetTray(e.currentTarget.dataset.mods.split('.')));
  on('input[name="modcomboScope"]', 'change', e => {
    state.modcomboScope = e.currentTarget.value;
    repaintModcombo();
  });
  on('.modcombo-clean-cb', 'change', e => modcomboSetClean(e.currentTarget.checked));
  on('.modcombo-show-dirty', 'click', () => modcomboSetClean(false));
  on('.modcombo-synth', 'click', e => runModcomboSynth(e.currentTarget));
}

async function runModcomboSynth(btn) {
  const row = btn.closest('.modcombo-row');
  const out = row && row.querySelector('.modcombo-synth-out');
  if (!out) return;
  btn.disabled = true;
  // A shared studio keeps nvdisasm off, so nothing asks it.
  out.innerHTML = `<span class="modcombo-pending">building an encoding${state.shared ? '' : ' and asking nvdisasm'}…</span>`;
  let d;
  try {
    const r = await lifecycle.fetch('/api/modcombo_synth', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ arch: state.arch || state.archPrimary, vk: btn.dataset.vk,
                             mods: modcomboTray().join(','), oracle: true,
                             // The example must not ride a value the tick excludes.
                             clean_only: !!state.modcomboClean }),
    });
  if (!lifecycle.alive) return;
    if (r.status === 404) {
      out.textContent = "This viewer does not support encoding checks.";
      return;
    }
    d = await r.json();
  if (!lifecycle.alive) return;
  } catch (err) {
  if (!lifecycle.alive) return;
    out.innerHTML = `<span class="modcombo-refused">synthesis unreachable: ${escapeHtml(String(err))}</span>`;
    return;
  } finally { btn.disabled = false; }
  if (!d.ok) { out.innerHTML = `<span class="modcombo-refused">REFUSED: ${escapeHtml(d.error || 'unknown')}</span>`; return; }
  if (d.verdict !== 'routed') {
    out.innerHTML = `<span class="modcombo-defect">${escapeHtml(d.verdict)}${d.reason ? ': ' + escapeHtml(d.reason) : ''}`
      + (d.attempts?.length ? ` — tried ${d.attempts.length} seed${d.attempts.length === 1 ? '' : 's'}, last: ${escapeHtml(d.attempts[d.attempts.length - 1].why)}` : '') + `</span>`;
    return;
  }
  const oracleCls = d.oracle === 'ok' ? 'modcombo-ok' : d.combo === 'oracle-confirmed' ? 'modcombo-partial' : 'modcombo-defect';
  const oracleWord = d.oracle === 'ok' ? 'nvdisasm agrees exactly'
    : d.oracle === 'illegal' ? 'nvdisasm REFUSES these bytes' : d.combo === 'oracle-confirmed'
        ? 'nvdisasm prints the whole combination; the two renders differ elsewhere (an operand-render defect, surfaced not hidden)'
        : 'nvdisasm renders it differently';
  // The hash's ic: and the endpoint's ic_hex are the same number, MSB-first; only the padding differs.
  const vk = d.vk || btn.dataset.vk || '';
  const icHex = String(d.ic_hex || '');
  const opName = btn.dataset.base || modcomboOpNameForVk(vk);
  const deep = opName ? `${buildOpHash(opName, vk)}/ic:${encodeURIComponent(icHex)}` : '';
  const load = deep
    ? `<div class="modcombo-actions"><a class="modcombo-load" href="${escapeHtml(deep)}" data-vk="${escapeHtml(vk)}" data-ic="${escapeHtml(icHex)}">→ set these bits in the editor</a></div>`
    : '';
  out.innerHTML = `<div class="modcombo-synth-card">`
    + `<code class="modcombo-hex copyable" data-copy="${escapeHtml(icHex)}" title="128-bit encoding. Click to copy.">${escapeHtml(icHex)}</code>`
    + `<div class="modcombo-cmp"><span class="modcombo-lbl">ours</span><code class="copyable" data-copy="${escapeHtml(d.text || '')}" title="click to copy">${escapeHtml(d.text || '')}</code></div>`
    // A shared studio keeps nvdisasm off, so nothing was compared and its sentence says so.
    + (offSentence(d) ? `<span class="modcombo-note">${escapeHtml(offSentence(d))}</span>`
      : `<div class="modcombo-cmp"><span class="modcombo-lbl">nvdisasm</span><code class="copyable" data-copy="${escapeHtml(d.oracle_text || '')}" title="click to copy">${escapeHtml(d.oracle_text || '—')}</code></div>`
        + `<span class="modcombo-verdict ${oracleCls}">${escapeHtml(oracleWord)}</span>`)
    + `<span class="modcombo-note-inline">seed: ${escapeHtml(d.seed || '')}${d.cached ? ' · cached' : ''}</span>` + load + `</div>`;
  out.querySelectorAll('.copyable').forEach(el => {
    lifecycle.listen(el, 'click', () => copyWithFlash(el, el.dataset.copy || el.textContent, { label: false }));
  });
  const loadLink = out.querySelector('.modcombo-load');
  if (loadLink) lifecycle.listen(loadLink, 'click', e => {
    // Modified and middle clicks keep the href.
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    if (loadIcIntoBitEditor(loadLink.dataset.vk, loadLink.dataset.ic)) e.preventDefault();
  });
}

function modcomboOpNameForVk(vk) {
  for (const op of (state.opList || []))
    if ((op.variants || []).some(v => v.key === vk)) return op.name;
  return '';
}

function _isaComboBandEl() {
  let band = document.getElementById('isaComboBand');
  if (!band) {
    const forms = _isaFormsBandEl();
    if (!forms || !forms.parentNode) return null;
    band = document.createElement('div');
    band.id = 'isaComboBand';
    forms.parentNode.insertBefore(band, forms);
  }
  return band;
}

function updateIsaComboBand(q) {
  const band = _isaComboBandEl();
  if (!band) return;
  const toks = modcomboNormalize(q || '');
  if (toks.length < 2) { band.innerHTML = ''; band.dataset.q = ''; return; }
  if (band.dataset.q === toks.join('.')) return;
  band.dataset.q = toks.join('.');
  band.innerHTML = `<div class="isa-forms-offer">`
    + `<button type="button" class="ptx-toolbar-btn" id="isaComboGo">⌗ which variants emit ${escapeHtml(toks.join(' + '))} together?</button>`
    + ` <label class="modcombo-clean" title="Use only carrier values that print real ISA tokens"><input type="checkbox" class="modcombo-clean-cb"${modcomboCleanOnly() ? ' checked' : ''}> clean only (no ???/INVALID)</label>`
    + ` <span class="isa-forms-hint">schema-derived, client-side, and it covers combinations no compiler ever emitted</span>`
    + `</div><div id="isaComboOut"></div>`;
  // Bind now: the tick is clickable before any results.
  bindModcomboPanel(band);
  const go = band.querySelector('#isaComboGo');
  if (go) lifecycle.listen(go, 'click', () => {
    modcomboSetTray(toks);
    const out = document.getElementById('isaComboOut');
    if (out) { out.innerHTML = modcomboPanelBody({ cleanOnly: modcomboCleanOnly() }); bindModcomboPanel(band); }
  });
}

export { bindModcomboPanel, modcomboAddToken, modcomboNormalize, modcomboTray, renderModcomboPanel,
  updateIsaComboBand };
