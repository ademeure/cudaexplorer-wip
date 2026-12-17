'use strict';
/* ===== pure diff logic — node-testable, no DOM (tests/js_arch_diff_*.mjs) ===== */
function stripKey(k) { return k.replace(/^\d+\./, ''); }

/* Canonical placeholder-token predicate — mirror of _SUPPRESSED_MOD_VALUES
   (tools/schema_decode.py, regen-rs decoder.rs): reserved or underived entries in
   the learned modifier tables (INVALID6, UNKNOWN2, ???0). Not real ISA tokens, so
   cross-arch churn in them is derivation noise and goes to a reserved bucket. A
   dotted token counts as placeholder-containing when ANY part matches. */
const PLACEHOLDER_RE = /^(INVALID\d*|UNKNOWN\d*|\?+.*)$/;
const QUESTION_PLACEHOLDER_RE = /^\?+.*/;
function isPlaceholderPart(p) { return PLACEHOLDER_RE.test(p); }
function tokenHasPlaceholder(tok) { return tok.split('.').some(isPlaceholderPart); }
/* Witness sources kept per (opcode, token). The certifier is only ever sent this
   many (armModifierWitness slices to it), so recording more is pure cost — and on
   a legacy SYNTH_MEM table it was the dominant cost of deriveArch. */
const MAX_WITNESS_SOURCES = 256;

/* One variant's modifier vocabulary, in the three buckets named below. The
   schema's `compound` flag is never consulted: it is a producer artifact (the
   same STG value table carries it on sm_100a and lacks it on sm_103a),
   so obeying it invented phantom rows for character-identical tables.
   flags[] and constant_modifiers are vocabulary too. */
function addVariantModifierTokens(v, base, op, vocab, vocabRsv, vocabChains,
                                  variant = null, schemaKey = null) {
  // bucket -> [op Set field, cross-opcode vocab Map, op source Map, sig Map]
  const buckets = {
    // TOKENS: every value split on '.' into atoms, on every arch
    tok:   ['tokens',    vocab,       'tokenSources',    '_tokenSourceSigs'],
    // reserved: any value with a placeholder part, so the other two stay real
    rsv:   ['tokensRsv', vocabRsv,    'tokenSourcesRsv', '_tokenSourceSigsRsv'],
    // COMBINATIONS: every dotted value ALSO kept whole (CONSTANT.VC.PRIVATE)
    chain: ['chains',    vocabChains, 'chainSources',    '_chainSourceSigs'],
  };
  const record = (tok, bucket, source = null) => {
    const b = buckets[bucket];
    if (!tok || !b || !b[1] || !op[b[0]]) return;
    op[b[0]].add(tok);
    let set = b[1].get(tok);
    if (!set) b[1].set(tok, set = new Set());
    set.add(base);
    const smap = op[b[2]], sigmap = op[b[3]];
    if (!source || !smap || !sigmap) return;
    let sources = smap.get(tok);
    if (!sources) smap.set(tok, sources = []);
    if (sources.length >= MAX_WITNESS_SOURCES) return;
    let sigs = sigmap.get(tok);
    if (!sigs) sigmap.set(tok, sigs = new Set());
    const full = { variant, schema_key: schemaKey, ...source };
    const sig = JSON.stringify(full);
    if (!sigs.has(sig)) { sigs.add(sig); sources.push(full); }
  };
  /* One value of one modifier group: the whole spelling into its own bucket, then
     its atoms into the token layer. Atoms are split and placeholder-tested ONCE —
     this is the hot loop. */
  const recordValue = (raw, source) => {
    const whole = String(raw || '');
    if (!whole) return;
    if (!whole.includes('.')) { record(whole, isPlaceholderPart(whole) ? 'rsv' : 'tok', source); return; }
    const atoms = whole.split('.');
    let rsv = false;
    for (const atom of atoms) if (isPlaceholderPart(atom)) { rsv = true; break; }
    record(whole, rsv ? 'rsv' : 'chain', source);      // COMBINATION layer
    for (const atom of atoms)                           // TOKEN layer: atoms always
      if (atom) record(atom, isPlaceholderPart(atom) ? 'rsv' : 'tok', source);
  };

  for (let gi = 0; gi < (v.modifier_groups || []).length; gi++) {
    const g = v.modifier_groups[gi];
    const entries = Object.entries(g.values || {}).filter(([, value]) => value);
    for (const [key, value] of entries)
      recordValue(value, { kind: 'group', group_index: gi, value: Number(key) });
  }
  for (const token of v.constant_modifiers || [])
    recordValue(token, { kind: 'constant', token: String(token) });
  for (const flag of v.flags || []) {
    const tok = flag && flag.name;
    if (tok) recordValue(tok, { kind: 'flag', bit: flag.bit });
  }
}

/* Per-arch derivation from a parsed schema. Returns
   { arch, opcodes: Map(base -> {count, nVariants, shapes: Map(isaId -> [srcKeys]),
     tokens, tokensRsv, chains, tokenSources}),
     vocab, vocabRsv, vocabChains, nVariants, nOpcodes } */
function deriveArch(schema, archName = null) {
  const opcodes = new Map(), vocab = new Map(), vocabRsv = new Map(),
        vocabChains = new Map();
  const variants = schema.variants || {};
  let nVariants = 0;
  for (const key in variants) {
    const v = variants[key];
    nVariants++;
    const base = v.base_name || stripKey(key).split(/[_:]/)[0];
    let op = opcodes.get(base);
    if (!op) { op = { count: 0, nVariants: 0, shapes: new Map(), forms: new Map(), tokens: new Set(),
                      tokensRsv: new Set(), chains: new Set(),
                      tokenSources: new Map(), tokenSourcesRsv: new Map(),
                      chainSources: new Map(),
                      _tokenSourceSigs: new Map(), _tokenSourceSigsRsv: new Map(),
                      _chainSourceSigs: new Map() }; opcodes.set(base, op); }
    op.nVariants++;
    // ISA identity of a variant = base mnemonic + its opcode id: the 12-bit opcode
    // plus opcode bit 91 (the UR-operand form; the key convention MNEM_HHHH puts
    // it at bit 12). The schema KEY beyond that is representation — one arch
    // splits F2FP_083E into eight MUX children, another keeps one — so diffing
    // keys invented rows for identical encoding spaces. Every arch schema carries
    // opcode.value (+ opcode_parts for bit 91); the stripped key is the fallback.
    const opv = v.opcode && Number.isInteger(v.opcode.value) ? v.opcode.value : null;
    const b91 = (v.opcode_parts || []).find(p => p && p.start === 91 && p.len === 1);
    const ext = opv !== null ? (opv | (b91 && b91.value ? 0x1000 : 0)) : null;
    const shape = ext !== null
      ? `${base}_${ext.toString(16).toUpperCase().padStart(4, '0')}`
      : stripKey(v.source_key || key);
    let srcs = op.shapes.get(shape);
    if (!srcs) op.shapes.set(shape, srcs = []);
    srcs.push(v.source_key || key);
    // The FORM of a variant = its id plus every other fixed opcode part (MUX /
    // mnem_select bits). Two arches can split one id differently; whether a form
    // one models is a form the other prints is the oracle's call (artifact kind
    // `forms`), so the signature is recorded in the tool's exact spelling.
    const extra = (v.opcode_parts || [])
      .filter(p => p && Number.isInteger(p.value) &&
                   !(p.start === 0 && p.role === 'opcode') && !(p.start === 91 && p.len === 1))
      .map(p => [Number(p.start), Number(p.len || 1), Number(p.value)])
      .sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
    const sig = shape + '|' + extra.map(([st, ln, val]) => `${st}:${ln}=${val}`).join(',');
    let fm = op.forms.get(shape);
    if (!fm) op.forms.set(shape, fm = new Map());
    if (!fm.has(sig)) fm.set(sig, []);
    fm.get(sig).push(v.source_key || key);
    addVariantModifierTokens(v, base, op, vocab, vocabRsv, vocabChains,
                             v.source_key || key, key);
  }
  // The matrix cell counts ISA opcode ids, not schema variants: a split is not a
  // difference (the drill-down still shows "×N" per id, muted).
  for (const op of opcodes.values()) op.count = op.shapes.size;
  // `arch` is the name the page loaded the schema under (sm_100a) — the key every
  // artifact uses; the schema's own _meta.arch is spelled SM100a.
  return { arch: archName || schema.arch || (schema._meta && schema._meta.arch) || '?',
           meta: schema._meta || {}, opcodes, vocab, vocabRsv, vocabChains,
           nVariants, nOpcodes: opcodes.size };
}

/* Directional A → B classification. "Changed" means more than a count mismatch:
   equal-sized variant sets with different shape keys or real modifier vocabulary
   are changes too. Reserved placeholders are omitted as derivation noise. */
function opcodeEntriesEqual(a, b) {
  // Same ISA opcode ids and the same real tokens. How many schema variants share
  // an id (a MUX/dtype split) is representation, not a change.
  if (!a || !b || a.shapes.size !== b.shapes.size ||
      a.tokens.size !== b.tokens.size) return false;
  for (const shape of a.shapes.keys()) if (!b.shapes.has(shape)) return false;
  for (const token of a.tokens) if (!b.tokens.has(token)) return false;
  return true;
}
function classifyOpcodePair(a, b) {
  if (!a && b) return 'added';
  if (a && !b) return 'removed';
  if (!a && !b) return 'unchanged';
  return opcodeEntriesEqual(a, b) ? 'unchanged' : 'changed';
}
function pairSummary(rows) {
  const out = { added: 0, removed: 0, changed: 0, unchanged: 0 };
  for (const row of rows) if (row.pairKind in out) out[row.pairKind]++;
  return out;
}
function viewerOpcodeHref(arch, op, variant = null, ic = null) {
  const parts = [`arch:${encodeURIComponent(arch)}`];
  if (op) parts.push(encodeURIComponent(op));
  if (variant) parts.push(`v:${encodeURIComponent(variant)}`);
  if (ic) parts.push(`ic:${encodeURIComponent(String(ic).replace(/^0x/, ''))}`);
  parts.push('view:browse');
  return 'index.html#' + parts.join('/');
}
function viewerTokenSearchHref(arch, token) {
  return `index.html#arch:${encodeURIComponent(arch)}/view:isa/iq:${encodeURIComponent(token)}`;
}
/* Numeric SM ordering — mirror of serve.py _arch_sort_key: first digit run, then
   the raw name. Column order is ALWAYS oldest → newest, independent of the
   A/B delta direction. */
function archSortKey(arch) {
  const m = String(arch).match(/(\d+)/);
  return m ? parseInt(m[1], 10) : -1;
}
function sortArchsOldestFirst(archs) {
  return archs.slice().sort((x, y) =>
    (archSortKey(x) - archSortKey(y)) || String(x).localeCompare(String(y)));
}

/* Which SMs boot checked when the user has never chosen. Booting the whole fleet
   parses and walks every projection on the main thread, and the legacy SMs
   dominate that cost; three modern SMs answer the question most visitors open
   the page with. The rest stay one checkbox away and fetch on demand. Falls back
   to the whole fleet when the preferred SMs cannot supply two columns. */
const DEFAULT_ARCH_PREFS = ['sm_100a', 'sm_103a', 'sm_120a'];
function defaultArchSelection(schemaArchs, prefs) {
  const have = new Set(schemaArchs);
  const picked = (prefs || DEFAULT_ARCH_PREFS).filter(a => have.has(a));
  return picked.length >= 2 ? picked : schemaArchs.slice();
}

/* Boot selection precedence: an explicit ?sel= (even empty), then a legacy
   ?a=&?b= pair, then the user's stored choice, then the default trio. Only SMs
   that actually publish a schema survive, so a stale link cannot check a dead
   box; a stored choice naming no live SM counts as "never chose". */
function initialArchSelection(params, schemaArchs, stored) {
  const have = new Set(schemaArchs);
  const keep = list => list.filter(a => have.has(a));
  if (params.sel !== null && params.sel !== undefined)
    return { archs: keep(String(params.sel).split(',').filter(Boolean)), source: 'url' };
  if (params.a && params.b) return { archs: keep([params.a, params.b]), source: 'url' };
  if (Array.isArray(stored)) {
    const kept = keep(stored);
    if (kept.length) return { archs: kept, source: 'stored' };
  }
  // "Never chose" also covers the SM the reader is browsing (the app's iframe
  // passes it as a ?b=-only emphasis URL): a default trio that left the PRIMARY
  // SM unchecked read as a bug. Cost is one extra derive for that SM.
  const base = defaultArchSelection(schemaArchs);
  if (params.b && have.has(params.b) && !base.includes(params.b))
    return { archs: base.concat([params.b]), source: 'default' };
  return { archs: base, source: 'default' };
}

/* Opcode matrix across derived arches. Row: { op, counts: (int|null)[], anyAbsent,
   allEqual, spread, uniqueTo: archIdx|-1, missingFrom: archIdx|-1 } */
/* Form-level status of one opcode id per arch: for every FORM some other arch
   models and this one does not, the oracle artifact says whether this arch prints
   those bits under the same mnemonic ('covered'), does not ('no'), prints them
   though this schema lacks the form ('gap'), or was not asked ('unverified');
   null when neither applies. */
function formStatuses(deriveds, op, shape, adj) {
  const per = deriveds.map(d => { const e = d.opcodes.get(op); return e && e.forms ? e.forms.get(shape) || null : null; });
  const union = new Set();
  for (const fm of per) if (fm) for (const sig of fm.keys()) union.add(sig);
  return deriveds.map((d, i) => {
    if (!per[i]) return null;
    let worst = null;
    for (const sig of union) {
      if (per[i].has(sig)) continue;
      const row = adj ? adj.get(adjKey('forms', op, sig, d.arch)) : null;
      const st = !row ? 'unverified' : row.verdict === 'COVERED' ? 'covered' : row.verdict === 'SCHEMA-GAP' ? 'gap'
        : CHAIN_REAL_VERDICTS.has(row.verdict) ? 'no' : 'unverified';
      const rank = { no: 3, gap: 2, unverified: 1, covered: 0 };
      if (worst === null || rank[st] > rank[worst]) worst = st;
    }
    return worst;
  });
}

function computeMatrix(deriveds, pairIdx = null, adj = null) {
  // pairIdx = [baselineIdx, targetIdx] into deriveds: the A→B delta direction is
  // keyed on the EXPLICIT pair, never on column position, so numeric column
  // sorting cannot flip added/removed semantics. Never INFER pair mode from
  // column count — 3 checked with 1 pending must not look like a pair.
  const pi = pairIdx && deriveds.length === 2 ? pairIdx : null;
  const union = new Set();
  for (const d of deriveds) for (const op of d.opcodes.keys()) union.add(op);
  const rows = [];
  let common = 0, differ = 0;
  const uniquePerArch = deriveds.map(() => 0);
  for (const op of union) {
    const ents = deriveds.map(d => d.opcodes.get(op) || null);
    const counts = ents.map(e => e ? e.count : null);   // raw variant count (see deriveArch)
    const present = counts.filter(c => c !== null);
    const anyAbsent = present.length < deriveds.length;
    // Equal means the SAME opcode ids everywhere, not merely equal counts.
    const idSig = ents.map(e => e ? [...e.shapes.keys()].sort().join('\u0001') : null);
    let allEqual = !anyAbsent && idSig.every(sg => sg === idSig[0]);
    // the same ids everywhere can still hide a real difference: a FORM the oracle
    // says another arch does not print ('no')
    let formDiffer = false;
    if (allEqual) {
      const e0 = ents[0];
      for (const shape of e0.shapes.keys()) {
        if (formStatuses(deriveds, op, shape, adj).includes('no')) { formDiffer = true; break; }
      }
      if (formDiffer) allEqual = false;
    }
    // relative variant-count spread among arches that have the opcode
    const mx = Math.max(...present), mn = Math.min(...present);
    const spread = present.length ? (mx - mn) / mx : 0;
    if (!anyAbsent) common++;
    if (anyAbsent || !allEqual) differ++;
    // Explicit per-arch uniqueness (only meaningful with 2+ arches):
    // present in exactly ONE arch / absent from exactly ONE arch.
    const presentIdx = [];
    counts.forEach((c, i) => { if (c !== null) presentIdx.push(i); });
    const uniqueTo = deriveds.length > 1 && presentIdx.length === 1 ? presentIdx[0] : -1;
    const missingFrom = deriveds.length > 1 && presentIdx.length === deriveds.length - 1
      ? counts.findIndex(c => c === null) : -1;
    if (uniqueTo >= 0) uniquePerArch[uniqueTo]++;
    let pairKind = pi
      ? classifyOpcodePair(deriveds[pi[0]].opcodes.get(op), deriveds[pi[1]].opcodes.get(op))
      : null;
    // a form the oracle says one side does not print is a change in pair mode too
    // (opcodeEntriesEqual compares ids + tokens only)
    if (pairKind === 'unchanged' && formDiffer) pairKind = 'changed';
    rows.push({ op, counts, anyAbsent, allEqual, spread, formDiffer,
                nAbsent: deriveds.length - present.length, uniqueTo, missingFrom,
                pairKind });
  }
  return { rows, total: union.size, common, differ, uniquePerArch,
           pair: pi ? pairSummary(rows) : null };
}

function sortMatrixRows(rows, mode) {
  const r = rows.slice();
  if (mode === 'diff') {
    const pairRank = row => row.pairKind === 'added' || row.pairKind === 'removed' ? 3
      : row.pairKind === 'changed' ? 2 : 0;
    r.sort((a, b) =>
      (pairRank(b) - pairRank(a)) ||            // semantic A/B deltas first
      (b.anyAbsent - a.anyAbsent) ||          // presence differences first
      (b.nAbsent - a.nAbsent) ||              // missing from more arches = more different
      (b.spread - a.spread) ||                // then largest relative count spread
      a.op.localeCompare(b.op));
  } else {
    r.sort((a, b) => a.op.localeCompare(b.op));
  }
  return r;
}

/* Drill-down for one opcode: shape rows plus token rows (real atoms, dotted
   combinations and reserved, each separately) across the same deriveds. */
function computeOpcodeDetail(deriveds, op, adj = null) {
  const shapeUnion = new Set(), tokenUnion = new Set(), tokenRsvUnion = new Set(),
        chainUnion = new Set();
  const ents = deriveds.map(d => d.opcodes.get(op) || null);
  for (const e of ents) {
    if (!e) continue;
    for (const s of e.shapes.keys()) shapeUnion.add(s);
    for (const t of e.tokens) tokenUnion.add(t);
    for (const t of e.tokensRsv) tokenRsvUnion.add(t);
    for (const t of e.chains || []) chainUnion.add(t);
  }
  const shapes = [...shapeUnion].sort().map(s => ({
    shape: s,
    per: ents.map(e => e ? (e.shapes.get(s) || null) : null),  // sourceKeys[] | null
  }));
  for (const s of shapes) {
    s.everywhere = s.per.every(p => p !== null);
    // Same id everywhere, split into a different number of schema variants:
    // representation only — unless the oracle says a FORM another arch models is
    // not printed here.
    s.formStatus = formStatuses(deriveds, op, s.shape, adj);
    s.formDiffer = s.formStatus.includes('no');
    s.splitOnly = s.everywhere && !s.formDiffer && new Set(s.per.map(p => p.length)).size > 1;
  }
  const mkTokens = (union, field) => [...union].sort().map(t => {
    const inArch = ents.map(e => !!(e && e[field] && e[field].has(t)));
    return { token: t, inArch, everywhere: inArch.every(Boolean) };
  });
  const chains = mkTokens(chainUnion, 'chains');
  for (const c of chains) {
    c.status = deriveds.map(d => chainStatus(d, op, c.token, adj));
    c.real = c.status.some(st => st === 'no' || st === 'gap' || st === 'unverified');
  }
  return { shapes,
           tokens: mkTokens(tokenUnion, 'tokens'),
           chains,
           tokensRsv: mkTokens(tokenRsvUnion, 'tokensRsv') };
}

/* Every status chainStatus() can return, and how each one is shown: `word` names
   an absent SM in a chip-group label, cls/glyph/why render one presence bubble,
   tone classes the label. A Map, never an object literal indexed by a status
   string — that inherits Object.prototype, so a status named 'toString' would
   read back a function. 'has', 'absent-op' and 'tok' are decided by the schemas;
   'covered', 'no', 'gap' and 'unverified' are the oracle's, because the page does
   NOT infer printability from the schema's own tables: it reads
   /api/xarch_adjudication. */
const CHAIN_STATUS = new Map([
  ['covered', { cls: 'expr', glyph: '≈', tone: 'dim', word: 'spelled via separate fields on (nvdisasm prints it)',
    why: 'nvdisasm prints this combination here too (oracle artifact: COVERED) — the schema only spells it via separate fields' }],
  ['unverified', { cls: 'unv', glyph: '?', tone: 'unv', word: 'no oracle verdict yet for',
    why: 'no oracle verdict for this combination yet — shown, not hidden' }],
  ['absent-op', { cls: 'absop', glyph: '·', tone: 'dim', word: 'instruction not modeled on',
    why: 'instruction not modeled — an opcode difference, not a vocabulary one' }],
  ['tok', { cls: 'off', glyph: '–', tone: 'dim', word: 'an atom is missing on',
    why: 'an atom of this combination is not in its vocabulary for this instruction — a token difference (see the token table), not a combination one' }],
  ['gap', { cls: 'unv', glyph: '!', tone: 'neg', word: 'printed by nvdisasm but missing from the schema on',
    why: 'nvdisasm prints this combination here, but this schema does not model it (oracle artifact: SCHEMA-GAP)' }],
  ['no', { cls: 'off', glyph: '–', tone: 'neg', word: 'not printed there per nvdisasm',
    why: 'nvdisasm does not print this combination for the witness word (oracle artifact)' }],
]);
// Verdicts that the other SM does not print the combination or form; SCHEMA-GAP is the opposite
// finding (nvdisasm prints it, the schema lacks it), a real difference of the tables, shown as 'gap'.
const CHAIN_REAL_VERDICTS = new Set(['ORACLE-DIFFERS', 'ROUTES-ELSEWHERE', 'ORACLE-REJECTS']);
function adjKey(kind, opcode, token, arch) { return [kind, opcode, token, arch].join('\u0001'); }
/* Rows for a stale arch (its served schema changed after the run) are dropped, so
   a stale artifact can never hide a row. */
function indexAdjudication(payload) {
  if (!payload || !payload.available || !Array.isArray(payload.rows)) return null;
  const stale = payload.stale || {};
  const idx = new Map();
  for (const r of payload.rows) {
    if (!r || !r.kind || !r.opcode || !r.token || !r.missing) continue;
    if (stale[r.missing]) continue;
    // the server already drops rows whose per-row schema shas do not match the
    // served bytes; a row without that binding is never used here either
    if (!r.schema_sha256 || typeof r.schema_sha256 !== 'object') continue;
    // …and bound for EVERY arch the row involves (have + missing)
    const need = [...(Array.isArray(r.have) ? r.have : []), r.missing];
    if (need.some(a => !(a in r.schema_sha256))) continue;
    for (const a of Object.keys(r.schema_sha256)) if (stale[a]) { r._stale = true; break; }
    if (r._stale) continue;
    idx.set(adjKey(r.kind, r.opcode, r.token, r.missing), r);
  }
  idx.meta = payload._meta || {};
  idx.stale = stale;
  return idx;
}
function chainStatus(d, base, chain, adj) {
  const e = d.opcodes.get(base);
  if (!e) return 'absent-op';
  if (e.chains && e.chains.has(chain)) return 'has';
  const atoms = chain.split('.').filter(Boolean);
  if (!atoms.every(a => e.tokens.has(a))) return 'tok';
  const row = adj ? adj.get(adjKey('combos', base, chain, d.arch)) : null;
  if (!row) return 'unverified';
  if (row.verdict === 'COVERED') return 'covered';
  if (row.verdict === 'SCHEMA-GAP') return 'gap';
  if (CHAIN_REAL_VERDICTS.has(row.verdict)) return 'no';
  return 'unverified';                        // NO-WORD: nothing to hand the oracle
}

/* Global vocabulary diff: entries not in every arch. `field` selects the real atom
   ('vocab'), the dotted combination ('vocabChains') or the reserved ('vocabRsv')
   vocabulary. Row: { token, opcode, opcodes, has[], nArch, status[], real } */
function computeVocabDiff(deriveds, field = 'vocab', includeCommon = false, adj = null) {
  // One row per (instruction, token): presence is judged ON THAT INSTRUCTION. A row
  // keyed on the token spelling alone rolled every carrier together and could hide
  // a real difference behind another carrier. The renderer groups by instruction.
  const union = new Set();
  for (const d of deriveds) for (const t of d[field].keys()) union.add(t);
  const rows = [];
  for (const t of union) {
    const opSet = new Set();
    for (const d of deriveds) {
      const s = d[field].get(t);
      if (s) for (const b of s) opSet.add(b);
    }
    for (const b of [...opSet].sort()) {
      const has = deriveds.map(d => { const s = d[field].get(t); return !!(s && s.has(b)); });
      const nArch = has.reduce((a, x) => a + (x ? 1 : 0), 0);
      if (!includeCommon && nArch === deriveds.length) continue;  // common everywhere → not a diff
      const row = { token: t, opcode: b, has, nArch, opcodes: [b] };
      // Per-arch status beyond has/lacks: an arch that does not model the
      // instruction is an opcode difference ('absent-op'); for combinations the
      // oracle decides between 'covered', 'no' and 'unverified', and a missing
      // atom is a token difference ('tok'). Only 'no'/'unverified' make a
      // combination row a difference by default; token rows always are.
      row.status = deriveds.map((d, i) => {
        if (has[i]) return 'has';
        if (!(d.opcodes && d.opcodes.has(b))) return 'absent-op';
        if (field !== 'vocabChains') return 'no';
        return chainStatus(d, b, t, adj);
      });
      // A row whose every absent SM simply lacks the INSTRUCTION is the opcode
      // difference again (·), for tokens and combinations alike.
      row.real = row.status.some(st => st === 'no' || st === 'gap' || st === 'unverified');
      rows.push(row);
    }
  }
  rows.sort((a, b) => (a.nArch - b.nArch) ||       // fewest arches = most exotic
                      a.opcode.localeCompare(b.opcode) ||
                      a.token.localeCompare(b.token));
  return { rows, totalTokens: union.size };
}

/* "New on X" baseline: the last MAJOR generation change, a pure function of the
   SM number — 80 vs 75; 86/89/90 vs 80; 100/101/102 vs 90; 103/107/120/121 and
   later vs 100. N<=75 has no in-scope prior generation. */
function newGenBase(arch) {
  const n = archSortKey(arch);
  if (n >= 103) return 100;
  if (n >= 100) return 90;
  if (n >= 81) return 80;
  if (n >= 76) return 75;
  return null;
}
/* The LOADED arch representing that base generation (base 100 → sm_100a when
   loaded); null when no loaded arch matches → the option renders disabled. */
function newBaseArch(arch) {
  const base = newGenBase(arch);
  return base === null ? null
    : state.order.find(a => archSortKey(a) === base) || null;
}

/* Presence-filter predicate factory. mode: '' | 'differ' | 'new:<arch>' |
   'uniq:<arch>' | 'miss:<arch>'. ARCH-IDENTITY keyed, never index keyed: a
   checkbox change must not silently retarget the filter to a different SM.
   Works for matrix rows (counts[]) and vocab rows (has[]). */
function presencePred(mode) {
  if (!mode) return () => true;
  if (mode === 'differ') return r => r.counts
    ? (r.pairKind ? r.pairKind !== 'unchanged' : (r.anyAbsent || !r.allEqual))
    : true;
  const m = mode.match(/^(uniq|miss|new):(.+)$/);
  if (!m) return () => true;
  const i = state.order.indexOf(m[2]);
  if (i < 0) return () => true;
  const hasAt = (r, j) => r.counts ? r.counts[j] !== null : r.has[j];
  if (m[1] === 'new') {
    const b = newBaseArch(m[2]);
    const j = b ? state.order.indexOf(b) : -1;
    if (j < 0 || j === i) return () => true;   // no loaded base → option is disabled anyway
    return r => hasAt(r, i) && !hasAt(r, j);
  }
  const nPresent = r => (r.counts || r.has).reduce((a, _, j) => a + (hasAt(r, j) ? 1 : 0), 0);
  return m[1] === 'uniq'
    ? r => hasAt(r, i) && nPresent(r) === 1
    : r => !hasAt(r, i);
}

function esc(s) { return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
function fmtMB(b) { return (b / 1048576).toFixed(1) + ' MB'; }
function fmtCount(n) {
  if (!n) return '0';
  if (n >= 1e6) return (n / 1e6).toFixed(n >= 1e7 ? 0 : 1) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(n >= 1e4 ? 0 : 1) + 'k';
  return String(n);
}
function hasSchema(entry) {
  const url = entry?.schema_url || entry?.url || entry?.assets?.schema || null;
  return entry?.capabilities
    ? !!(entry.capabilities.schema || entry.capabilities.browse)
    : !!url;
}
function displayArch(arch) { return String(arch || '').replace(/^sm_/, 'SM '); }

function modifierWitnessKey(arch, op, token, absent) {
  return JSON.stringify([arch, op, token, absent.slice().sort()]);
}

/* published cross-arch modifier evidence — api/modifier_xarch_evidence is the
   publication-time proof inventory: unlike the interactive endpoint it covers
   EVERY schema-derived claim, including the ones that failed certification, and
   its _meta.status may itself say "incomplete". An unproven claim is displayed
   with an explicit warning — never hidden, never allowed to look like "no data".
   Absent artifact ⇒ null store ⇒ every path below degrades to live behaviour. */
function modifierWitnessClaimKey(arch, op, token) {
  return JSON.stringify([String(arch || '').toLowerCase(), String(op || ''),
                         String(token || '')]);
}

/* Index by (arch, op, token) — ALL statuses, so the unproven population is
   queryable. The server envelope is preferred where it carries numbers, but every
   count is ALSO derived from the delivered rows: a disagreement between the two
   is reported rather than smoothed over. */
function modifierXarchIndex(payload) {
  const claims = payload && Array.isArray(payload.claims) ? payload.claims : [];
  const index = new Map();
  const seen = { claims: claims.length, verified: 0, rejected: 0, inconclusive: 0 };
  for (const row of claims) {
    if (!row || typeof row !== 'object') continue;
    const status = String(row.status || 'inconclusive');
    if (status === 'verified') seen.verified++;
    else if (status === 'rejected') seen.rejected++;
    else seen.inconclusive++;
    const key = modifierWitnessClaimKey(row.arch, row.op, row.token);
    const bucket = index.get(key);
    if (bucket) bucket.push(row); else index.set(key, [row]);
  }
  const meta = (payload && payload._meta) || {};
  const env = (payload && payload.counts) || {};
  const num = v => (typeof v === 'number' && isFinite(v) ? v : null);
  const counts = {};
  let mismatch = false;
  for (const field of ['claims', 'verified', 'rejected', 'inconclusive']) {
    const declared = num(env[field]);
    counts[field] = declared == null ? seen[field] : declared;
    if (declared != null && declared !== seen[field]) mismatch = true;
  }
  counts.unproven = counts.rejected + counts.inconclusive;
  const label = (payload && payload.publication) || meta.publication || null;
  return {
    index, meta, counts, seen, mismatch,
    publication: (label && typeof label === 'object') ? label : null,
    incomplete: payload?.incomplete === true
             || String(meta.status || '') === 'incomplete',
  };
}

/* The artifact row covering a rendered claim. A row covers the claim when every
   architecture it claims absent-from includes the ones this render asks about. An
   UNPROVEN row outranks a verified one: the warning is the fact that must not be
   hidden, and a broader verified cohort cannot un-fail this claim. */
function modifierXarchLookup(store, arch, op, token, absent) {
  const rows = store && store.index
    ? store.index.get(modifierWitnessClaimKey(arch, op, token)) : null;
  if (!rows || !rows.length) return null;
  const want = (absent || []).map(a => String(a).toLowerCase());
  const covers = rows.filter(row => {
    const have = (row.absent_archs || []).map(a => String(a).toLowerCase());
    return want.every(a => have.includes(a));
  });
  if (!covers.length) return null;
  return covers.find(row => String(row.status || '') !== 'verified') || covers[0];
}

/* Short badge-sized class for a failure: the FIRST clause of the server's
   ';'-joined reason trail, which serve.py caps at 1024 chars. */
function witnessErrorClass(error, limit = 96) {
  const first = String(error == null ? '' : error).split(';')[0].trim();
  if (!first) return 'no reason recorded';
  return first.length > limit ? first.slice(0, limit - 1) + '…' : first;
}

/* Namespace-scoped absence: the token IS still decodable on that SM, under a
   DIFFERENT mnemonic. The difference is real only inside this instruction's
   namespace, and the row must say so. */
function witnessRendersAs(result) {
  const rows = result && Array.isArray(result.absent) ? result.absent : [];
  return rows.filter(r => r && r.renders_as)
             .map(r => ({ arch: String(r.arch || ''), rendersAs: String(r.renders_as) }));
}

/* How each verdict kind reads on a token link, keyed by the kind classifyModifier-
   Evidence returns (plus 'unverified', its pre-artifact live form). A Map, never an
   object literal indexed by a kind string — that inherits Object.prototype. */
function classifyModifierEvidence(published, live) {
  const pubStatus = published ? String(published.status || 'inconclusive') : null;
  const liveStatus = live ? String(live.status || 'inconclusive') : null;
  const proof = liveStatus === 'verified' ? live
              : (pubStatus === 'verified' ? published : null);
  const failed = (liveStatus !== null && liveStatus !== 'verified') ? live
               : ((pubStatus !== null && pubStatus !== 'verified') ? published : null);
  if (!proof && !failed) return { kind: 'pending', source: null, rendersAs: [] };
  const link = row => (row && row.ic_hex && row.vk)
    ? { vk: row.vk, ic_hex: row.ic_hex } : null;
  if (proof) {
    const base = {
      source: liveStatus === 'verified' ? 'live' : 'published',
      status: 'verified', link: link(proof), rendersAs: witnessRendersAs(proof),
      proof, failed,
    };
    if (!failed) return { kind: 'verified', ...base };
    return { ...base, kind: 'disputed', status: String(failed.status || 'inconclusive'),
             errorClass: witnessErrorClass(failed.error) };
  }
  return {
    kind: 'unproven',
    source: (liveStatus !== null && liveStatus !== 'verified') ? 'live' : 'published',
    status: String(failed.status || 'inconclusive'),
    errorClass: witnessErrorClass(failed.error),
    link: link(failed), rendersAs: [], proof: null, failed,
  };
}
function pairFilterForComparison(currentMode, previousKey, pairRoute) {
  const key = Array.isArray(pairRoute) && pairRoute.length === 2
    ? pairRoute.join('\x1f') : '';
  if (!key) return { key: '', mode: '' };
  return { key, mode: key === previousKey ? currentMode : 'modified' };
}
function pairFilterPass(row, mode) {
  if (!mode) return true;
  if (mode === 'modified') return ['added', 'removed', 'changed'].includes(row.pairKind);
  return row.pairKind === mode;
}

/* Per-arch presence filters. Options follow the current comparison's arch set and
   a still-valid selection survives recompares. Order: all, differ, 'new on X',
   'missing from X', 'unique to X'. Zero-entry options are disabled; counts are
   computed per select (matrix rows vs vocab rows). */
function attClassify(counts) {
  let real = 0, present = 0, zero = 0;
  for (const c of counts) {
    if (c == null) continue;
    present++;
    if (c > 0) real++; else zero++;
  }
  return { real, present, zero };
}

/* Sort comparator for attestation rows. col: 'vk' | 'real' | an arch name. n/a
   (null) cells sort LAST in both directions — distinct from a real 0. */
function attestRowCompare(a, b, col, dir, archs) {
  let d;
  if (col === 'vk') d = a[0].localeCompare(b[0]) * dir;
  else if (col === 'real') d = (attClassify(a[1]).real - attClassify(b[1]).real) * dir;
  else {
    const i = archs.indexOf(col);
    const av = i >= 0 ? a[1][i] : null, bv = i >= 0 ? b[1][i] : null;
    if (av == null && bv == null) d = 0;
    else if (av == null) d = 1;
    else if (bv == null) d = -1;
    else d = (av - bv) * dir;
  }
  return d || a[0].localeCompare(b[0]);
}

/* Family-search query for an APPROXIMATE (ins_key ≈) cell: the last word of the
   stripped key that IS an opcode base on that arch (2376.MSM_WARPSYNC_ must find
   WARPSYNC, not "MSM"), else the first word. */
function attestSearchQuery(vk, hasBase) {
  const words = stripKey(vk).split(/[^A-Za-z0-9?]+/).filter(w => /[A-Za-z]/.test(w));
  if (hasBase) for (let i = words.length - 1; i >= 0; i--) if (hasBase(words[i])) return words[i];
  return words[0] || stripKey(vk);
}

/* Link routing for one green attestation cell. ≈ counts must NEVER deep-link the
   vk on that arch — the exact key may not exist in its schema — so they route to
   that arch's ISA search; exact counts deep-link CONFIRMED entries only. keyMap:
   schema dict key OR source_key → { base, src }, so alias keys resolve to the
   source_key the main viewer's v: contract expects. Unconfirmable stays
   unlinked. */
function attestCellHref(arch, vk, approx, keyMap, hasBase) {
  if (approx) return viewerTokenSearchHref(arch, attestSearchQuery(vk, hasBase));
  const hit = keyMap && keyMap.get(vk);
  return hit ? viewerOpcodeHref(arch, hit.base, hit.src) : null;
}

/* Per-arch link data from the arch's LOADED raw schema (the derived view drops
   dict keys that alias a source_key): every variant dict key AND source_key →
   { base, src }. undefined until fetched, so links degrade rather than guess. */
function shortArch(a) { return String(a).replace(/^sm_/, ''); }

/* Arch to open an instruction on: it must carry the token ON that opcode — prefer
   the emphasis/browsed SM, else the newest carrier. */
function vocabLinkArch(r, op) {
  const cur = emphasisArch();
  const cands = state.order.filter((_, i) => r.has[i]);
  const ordered = cands.includes(cur)
    ? [cur, ...cands.filter(x => x !== cur).reverse()]
    : cands.slice().reverse();
  for (const a of ordered) {
    const s = state.derived.get(a)?.vocab?.get(r.token);
    if (s && s.has(op)) return a;
  }
  return ordered[0] || null;
}

function vocabTokenRowHtml(r, linked, groupOp) {
  const pres = state.order.map((a, i) => {
    const on = r.has[i];
    const st = r.status ? r.status[i] : (on ? 'has' : 'no');
    const s = on ? null : CHAIN_STATUS.get(st);
    const cls = on ? 'on' + (r.nArch === 1 ? ' hot' : '') : s ? s.cls : 'off';
    const title = on ? (r.nArch === 1 ? `unique to ${a}` : `present in ${a}`)
                : s ? `${a}: ${s.why}` : `NOT in ${a}`;
    return `<span class="vb ${cls}" title="${esc(title)}">${on ? '✓' : s ? s.glyph : '–'}</span>`;
  }).join('');
  const ops = r.opcodes || [];
  // Show the group's own instruction first; the remaining carriers keep their
  // sorted order.
  const disp = groupOp && groupOp !== '—' && ops.includes(groupOp)
    ? [groupOp, ...ops.filter(o => o !== groupOp)] : ops;
  let ins = '—';
  let token = esc(r.token);
  if (disp.length) {
    const arch0 = linked ? vocabLinkArch(r, disp[0]) : null;
    // The family label is deliberately inert. The token becomes a deep link only
    // after the server certifies exact bits on the owning SM and a different
    // decode on every selected SM where the claim is absent.
    ins = esc(disp[0]);
    if (arch0) {
      const absent = state.order.filter((a, i) => !r.has[i] && a !== arch0);
      token = `<a data-modifier-witness="1" data-witness-arch="${esc(arch0)}" ` +
        `data-witness-op="${esc(disp[0])}" data-witness-token="${esc(r.token)}" ` +
        `data-witness-absent="${esc(JSON.stringify(absent))}">${esc(r.token)}</a>`;
    }
    if (disp.length > 1)
      ins += `<span class="op-more" title="${esc(disp.join(', '))}">+${disp.length - 1}</span>`;
  }
  return `<tr class="vtok"><td>${pres}</td><td class="ins-cell">${ins}</td>` +
    `<td class="tok-cell">${token}</td></tr>`;
}

function fmtBubble(cnt, total) {
  if (total && cnt >= total) return 'ALL';
  if (cnt >= 1000) return Math.floor(cnt / 1000) + 'K';
  return String(cnt);
}

