// The line handed back to a host: composing, repairing and checking it.
import { regCount } from './base.js';
import { writeWindows } from './modsolve.js';
import { INLINE_HINT, SCRATCH_NAME, VREG_ALIASES, SENTINEL_RE, pickWords, placeholderToken, scratchClassOf } from './route.js';
import { hiddenOf } from './fields.js';

// The line the host gets back (atlas-embed@1 `state.line`): `head` with the host's operands carried by
// slot onto `form`. It never means other than what the reader wrote: a written slot keeps its text while
// it fits the slot's kind, and one that no longer fits is the reader's to fill. An unwritten slot stays
// out when optional or unprinted; a write-only one gets the print's sentinel (PT, RZ discard the output)
// or the one all the head's rows print. Anything else gets a placeholder (`<B>`), never a real-looking
// value (the print's 0x1 made `IMAD R2, R2, 0x1, R7`, which nvdisasm prints as IMAD.IADD); inline gets a
// fresh binder or scratch. `filled` lists each (`placeholder`, `replaced`, `example`); `dropped` the
// operands with no slot left. `widths` sizes fresh uniform scratch (UD, UQ, UX).
function composeLine(host, form, head, ic, ev = [], reads = null, widths = null) {
  const inline = host.context === 'inline';
  const ops = form.operands.filter(o => !o.never);
  const defaults = host.context === 'inline' && host.defaults && host.defaults.head === head && host.defaults.form === form.vk
    ? new Map(host.defaults.slots.map(s => [s.slot, s.text])) : new Map();
  const checkedDefaults = host.context === 'inline' && host.defaults && !host.defaults.error
    && host.defaults.head === head && host.defaults.form === form.vk;
  // The form says write-only and the head's own reading does not say otherwise (IADD3.X reads the Pd2
  // IADD3 only writes).
  const writeOnly = o => o.dir === 'w' && !(reads && reads.has(o.label));
  const printed = ic.samplePrinted(form);
  // Where the line's own form labels its sources otherwise (F2FP.PACK_AB prints B and C, UNPACK_B's are A
  // and B), its sources go to this form's printed sources in order, each move said.
  const by = new Map(host.slots.map(s => [s.slot, s]));
  const movedFrom = new Map();
  const labels = new Set(ops.map(o => o.label));
  if (host.slots.some(s => !labels.has(s.slot))) {
    const dest = o => o.dir === 'w';
    const pr = ic.samplePrinted(form);
    // The form's destinations must all be the line's by label (BMOV's D is no source of PQUAD's), and only
    // printed, non-optional sources take a moved one.
    const destsKnown = ops.some(dest) && ops.filter(dest).every(o => host.slots.some(s => s.slot === o.label));
    const hostSrc = host.slots.filter(s => { const o = ops.find(x => x.label === s.slot); return !o || !dest(o); })
      .sort((a, b) => a.i - b.i);
    const formSrc = ops.filter((o, j) => !dest(o) && !o.cond && (!pr || pr[j] != null));
    // Only a shifted naming: a slot this form lacks, with the rest in place, is dropped as before.
    const shifted = hostSrc.some((s, k) => { const f = formSrc.findIndex(o => o.label === s.slot); return f >= 0 && f !== k; });
    // A misfit is the reader's to replace there.
    const fits = hostSrc.every((s, k) => formSrc[k] && ic.tokenFits((inline ? ic.readInline(s.text) : s.text).replace(/\.reuse\b/g, ''), formSrc[k].kind) > 0);
    if (destsKnown && shifted && fits && hostSrc.length && hostSrc.length <= formSrc.length) {
      for (const s of hostSrc) by.delete(s.slot);
      hostSrc.forEach((s, k) => {
        const o = formSrc[k];
        by.set(o.label, s);
        if (o.label !== s.slot) movedFrom.set(o.label, s.slot);
      });
    }
  }
  const names = new Set();
  for (const t of host.written) for (const m of String(t).matchAll(/[$!]\$?([A-Za-z_]\w*)/g)) names.add(m[1]);
  const fresh = want => { let n = want; for (let k = 2; names.has(n); k++) n = want + k; names.add(n); return n; };
  // Each class counts its own groups past any the line already names: the next UD after UD0 is UD1.
  const count = {};
  for (const t of host.written) for (const m of String(t).matchAll(SCRATCH_NAME)) {
    const cls = VREG_ALIASES[m[1]] || m[1];
    count[cls] = Math.max(count[cls] || 0, Number(m[2]) + 1);
  }
  // Scratch the line writes is finished; scratch it reads holds no value yet.
  const scratch = (cls, o) => {
    const n = cls + (count[cls] || 0);
    count[cls] = (count[cls] || 0) + 1;
    return writeOnly(o) ? { text: n, why: `${n} is scratch` }
      : { text: n, why: `${n} is scratch: set it before this line`, placeholder: true };
  };
  // A hint for a value or an address (a register says nothing), naming the neighbour head it came from.
  const example = (j, written) => {
    if (['R', 'UR', 'P', 'UP'].includes(ops[j].kind)) {
      // Unwritten: the sentinel the head's rows all print there, else the form's sample's.
      if (written) return null;
      const rs = rowSentinel(j);
      if (rs) return { t: rs, from: `every corpus row of ${head} at this form`, whole: true };
      const p = printed ? printed[j] : null;
      return p != null && SENTINEL_RE.test(p.trim()) ? { t: p.trim(), from: 'the form\'s sample' } : null;
    }
    for (const e of ev) if (e[j] != null && !SENTINEL_RE.test(e[j].trim())) return { t: e[j].trim(), from: e.head && e.head !== head ? e.head : null };
    return null;
  };
  // Only for a slot nobody wrote (IMAD.SHL.U32's C is RZ): a neighbour's rows or the reader's value never yield.
  const own = ev.filter(e => e.own);
  const rowSentinel = j => {
    const seen = own.map(e => (e[j] == null ? null : e[j].trim())).filter(t => t != null);
    return seen.length && seen.every(t => t === seen[0]) && SENTINEL_RE.test(seen[0]) ? seen[0] : null;
  };
  // A written slot that no longer fits gets the placeholder in either context: a fresh binder or scratch
  // would copy as an operand of its own.
  const placeholder = (o, j, written = false) => {
    // A sentinel discards an output; in a slot the line reads it would be a value nobody chose, so there it is the hint.
    const rs = !written && writeOnly(o) && ['R', 'UR', 'P', 'UP'].includes(o.kind) ? rowSentinel(j) : null;
    if (rs) return { text: rs, why: `every corpus row of ${head} at this form prints ${rs} here`, sentinel: true, src: 'rows' };
    if (inline && !written && (o.kind === 'P' || o.kind === 'UP')) return scratch(o.kind === 'UP' ? 'UVP' : 'VP', o);
    // A uniform slot wider than an octet is the reader's (the copy refuses it too_wide).
    const ucls = inline && !written && o.kind === 'UR' ? scratchClassOf('UR', widths && widths.get(o.label)) : null;
    if (ucls) return scratch(ucls, o);
    if (inline && !written && o.kind === 'R') {
      const n = fresh(/^[A-Za-z]/.test(o.label) ? o.label.toLowerCase() : 'x');
      return { text: '$' + n, why: `declare ${n}`, placeholder: true };
    }
    const ex = example(j, written);
    return { text: placeholderToken(o.label), placeholder: true, example: ex ? ex.t : null,
      why: pickWords(o) + (ex ? `, e.g. ${ex.t}${!ex.from ? '' : ex.whole ? ` (${ex.from} prints it)` : ` (as ${ex.from} prints it)`}` : '') };
  };
  const fill = (o, ph, why) => {
    const f = { slot: o.label, text: ph.text, why: why || ph.why };
    if (ph.sentinel) Object.assign(f, { sentinel: true, src: ph.src });
    if (ph.placeholder) f.placeholder = true;
    if (ph.example) f.example = ph.example;
    return f;
  };
  const operands = [], filled = [], dropped = [], used = new Set();
  ops.forEach((o, j) => {
    const w = by.get(o.label), p = printed ? printed[j] : null;
    if (w) {
      used.add(w.i);
      const read = (inline ? ic.readInline(w.text) : w.text).replace(/\.reuse\b/g, '');
      if (ic.tokenFits(read, o.kind) > 0) {
        // The reuse flag is the form's own bit: a form without one for this slot cannot print it. An inline row
        // may spell it .r, which stays as written where the form takes the flag.
        const long = inline ? ic.longReuse(w.text) : w.text;
        const noReuse = /\.reuse\b/.test(long) && Array.isArray(o.mods) && !o.mods.some(m => m && m.label === 'reuse');
        const text = noReuse ? long.replace(/\.reuse\b/g, '') : w.text;
        operands.push({ slot: o.label, text, from: 'host', i: w.i, orig: w.text });
        if (movedFrom.has(o.label)) filled.push({ slot: o.label, text, moved: movedFrom.get(o.label),
          why: `${text} is ${movedFrom.get(o.label)} in the line read; this form's sources are in the same order, so it is ${o.label} here` });
        if (noReuse) filled.push({ slot: o.label, text, replaced: w.text, respelled: true, why: `this form has no .reuse for ${o.label}` });
        return;
      }
      const ph = placeholder(o, j, true);
      operands.push({ slot: o.label, text: ph.text, from: 'placeholder', i: w.i, orig: w.text });
      filled.push({ ...fill(o, ph, `${w.text} does not fit ${o.label} (${o.kind_label || o.kind}): ${ph.why}`), replaced: w.text });
      return;
    }
    if (defaults.has(o.label)) {
      const text = defaults.get(o.label);
      operands.push({ slot: o.label, text, from: 'default' });
      filled.push({ slot: o.label, text, why: 'default', default: true });
      return;
    }
    if (checkedDefaults) return;
    if (o.cond || (printed && p == null)) return;
    // A slot written to gets the print's sentinel (the form's sample may be another head's); a slot read
    // from takes the head's own rows (rowSentinel), else the reader.
    if (p != null && SENTINEL_RE.test(p.trim()) && writeOnly(o)) {
      operands.push({ slot: o.label, text: p.trim(), from: 'sentinel' });
      filled.push({ slot: o.label, text: p.trim(), sentinel: true, src: 'print', why: `nvdisasm prints ${p.trim()} when unused` });
      return;
    }
    const ph = placeholder(o, j);
    operands.push({ slot: o.label, text: ph.text, from: ph.sentinel ? 'sentinel' : 'placeholder' });
    filled.push(fill(o, ph));
  });
  const slotOf = new Map(host.slots.map(s => [s.i, s.slot]));
  host.written.forEach((t, i) => {
    if (used.has(i) || t == null) return;
    const s = slotOf.get(i);
    dropped.push({ i, slot: s || null, text: t, why: s ? `this form has no ${s}` : 'no slot takes it' });
  });
  const line = [host.guard, head, operands.map(x => x.text).join(', ')].filter(Boolean).join(' ');
  return { line, operands, filled, dropped, unfinished: filled.some(f => f.placeholder),
    readSlots: ops.filter(o => !writeOnly(o)).map(o => o.label) };
}
// When a composed line does not assemble, the lines to try instead, fewest changes first: a value can decide
// how nvdisasm spells the head (IMAD with B = 0x1 prints as IMAD.IADD). A repair never changes what the reader
// wrote; it fills a write-only slot from a corpus row, drops an optional operand, adds an optional register,
// or hands a slot back as a placeholder asked about with a trial value. settleLine keeps the first that assembles.
const REPAIR_MAX = 12;
// repairLines.unsafe is a test hook (atlas_compose_sweep.py --unsafe-repairs): rows' values go straight
// into any slot, to prove the sweep's `rewritten` class sees such a line.
function repairLines(comp, form, ev, guard, head, ic) {
  const ops = form.operands.filter(o => !o.never);
  const at = new Map(comp.operands.map(x => [x.slot, x]));
  const out = [], seen = new Set([comp.line]);
  // an operand the reader wrote keeps its spelling of the reuse flag, an inline row's .r included
  const bare = t => ic.longReuse(t).replace(/\.reuse\b/g, '').trim();
  const regSlot = o => ['R', 'UR', 'P', 'UP'].includes(o.kind) && /^U?[RP]\d+$/.test(String(o.text || ''));
  const mine = o => at.has(o.label) && at.get(o.label).from !== 'placeholder';
  const reader = o => at.has(o.label) && at.get(o.label).from === 'host';
  const reads = new Set(comp.readSlots || ops.filter(o => o.dir !== 'w').map(o => o.label));
  const add = ({ sub = [], show = [], drop = [], adds = false }) => {
    const put = new Map(sub.map(([s, t]) => [s, t]).concat(show.map(x => [x.slot, x.trial])));
    const texts = [];
    for (const o of ops) {
      if (drop.includes(o.label)) continue;
      if (put.has(o.label)) texts.push(put.get(o.label));
      else if (at.has(o.label)) texts.push(at.get(o.label).text);
    }
    const line = [guard, head, texts.join(', ')].filter(Boolean).join(' ');
    if (seen.has(line) || out.length >= REPAIR_MAX) return;
    seen.add(line);
    const r = { line, sub, show, drop };
    if (adds) r.add = true;
    out.push(r);
  };
  // A sentinel into a write-only slot the atlas filled, else the slot handed to the reader.
  const change = (o, t, from) => (repairLines.unsafe ? { sub: [[o.label, t, from]] }   // the sweep's positive control
    : !reader(o) && !reads.has(o.label) && SENTINEL_RE.test(t)
    ? { sub: [[o.label, t, from]] } : { show: [{ slot: o.label, text: placeholderToken(o.label), trial: t, as: 'value', from }] });
  const merge = cs => ({ sub: cs.flatMap(c => c.sub || []), show: cs.flatMap(c => c.show || []) });
  const lift = (o, as) => ({ slot: o.label, text: placeholderToken(o.label), trial: o.text, as });
  const lifted = [];
  for (const e of ev) {
    const from = e.head || head, vals = [], lifts = [];
    ops.forEach((o, j) => {
      const t = e[j] == null ? null : e[j].trim();
      if (!t || !mine(o)) return;
      const b = bare(at.get(o.label).text);
      if (SENTINEL_RE.test(t) || (ic.tokenFits(t, 'I') === 2 && !t.startsWith('['))) { if (b !== t) vals.push(change(o, t, from)); }
      else if (SENTINEL_RE.test(b) && regSlot(o) && /^[-!~]?U?[RP]\d+/.test(t)) lifts.push(lift(o, 'lift'));
    });
    for (const c of vals) add(c);
    if (vals.length > 1) add(merge(vals));
    if (lifts.length) lifted.push({ ...merge(vals), extra: lifts });
  }
  // Every corpus row of the head, of any form, prints the same sentinel here (IMAD.MOV.U32's A).
  const fixed = [];
  for (const o of ops) {
    const t = comp.labelFixed && comp.labelFixed.get(o.label);
    if (t && reader(o) && ic.tokenFits(t, o.kind) === 2 && bare(at.get(o.label).text) !== t) fixed.push({ slot: o.label, text: placeholderToken(o.label), trial: t, as: 'fixed' });
  }
  for (const x of fixed) add({ show: [x] });
  if (fixed.length > 1) add({ show: fixed });
  const opt = ops.filter(o => o.cond && reader(o));
  for (const o of opt) add({ drop: [o.label] });
  if (opt.length > 1) add({ drop: opt.map(o => o.label) });
  for (const x of lifted) add({ sub: x.sub, show: x.show.concat(x.extra) });
  for (const o of ops.filter(o => o.cond && !at.has(o.label) && regSlot(o) && o.dir !== 'w')) add({ show: [lift(o, 'add')], adds: true });
  const sent = ops.filter(o => regSlot(o) && mine(o) && SENTINEL_RE.test(bare(at.get(o.label).text)));
  for (const o of sent) add({ show: [lift(o, 'lift')] });
  if (sent.length > 1) add({ show: sent.map(o => lift(o, 'lift')) });
  const wide = ops.filter(o => regSlot(o) && reader(o) && /^U?R\d+$/.test(bare(at.get(o.label).text)) && regCount(o.regs || []) > 1);
  for (const o of wide) add({ show: [lift(o, 'wide')] });
  if (wide.length > 1) add({ show: wide.map(o => lift(o, 'wide')) });
  return out;
}
// From the assembler's reason: a value that respells the head ("0x1 makes nvdisasm print .IADD"), one the
// head's token cannot go with, or neither.
function valueWhy(was, head, reason) {
  const extra = /cannot clear extra token '([^']+)'/.exec(reason || '');
  if (extra) return `${was} makes nvdisasm print .${extra[1]}; ${head} needs another value`;
  const missing = /no writer for missing token '([^']+)'/.exec(reason || '');
  if (missing) return `.${missing[1]} does not go with ${was}: ${head} needs another value`;
  return `${was} does not assemble as ${head}`;
}
// A handed-over slot becomes a placeholder with what it held (`replaced`), why, and the value the line
// assembled with as a hint; the line is then unfinished. `why0`: why the line failed as composed.
function applyRepair(comp, repair, form, head, guard, why0 = '') {
  const sub = new Map((repair.sub || []).map(([s, t, from]) => [s, { t, from }]));
  const show = new Map((repair.show || []).map(x => [x.slot, x])), drop = new Set(repair.drop || []);
  const at = new Map(comp.operands.map(x => [x.slot, x]));
  const touched = s => sub.has(s) || show.has(s) || drop.has(s);
  const operands = [], filled = comp.filled.filter(f => !touched(f.slot)), dropped = comp.dropped.slice();
  for (const o of form.operands.filter(q => !q.never)) {
    const x = at.get(o.label), was = x ? (x.orig != null ? x.orig : x.text) : null;
    if (drop.has(o.label)) {
      // A slot the head's print leaves out says so (UIMAD prints Ps only with .X).
      const hid = hiddenOf(o, new Set(String(head).split('.').slice(1)));
      if (x) dropped.push({ i: x.i, slot: o.label, text: was, why: hid && hid.by !== 'other' ? `${head} prints ${o.label} ${hid.why.replace(/^printed /, '')}` : `${head} has no ${o.label} here` });
    } else if (show.has(o.label)) {
      const h = show.get(o.label);
      operands.push({ slot: o.label, text: h.text, from: 'placeholder', i: x ? x.i : undefined, orig: x ? x.orig : undefined });
      const f = { slot: o.label, text: h.text, placeholder: true };
      if (x && x.from === 'host') f.replaced = was;
      if (h.as === 'value') {
        const src = h.from && h.from !== head ? ` (as ${h.from} prints it)` : '';
        f.example = h.trial;
        f.why = x && x.from === 'host' ? `${valueWhy(was, head, why0)}, e.g. ${h.trial}${src}` : `${pickWords(o)}, e.g. ${h.trial}${src}`;
      } else if (h.as === 'add') {
        f.why = `${head} needs ${o.label} here: ${pickWords(o)}`;
      } else if (h.as === 'fixed') {
        f.example = h.trial;
        f.why = `${head} prints ${h.trial} here (every corpus row of it), not ${was}: ${pickWords(o)}`;
      } else if (h.as === 'echo') {
        f.example = h.trial;
        f.why = was != null && x && x.from === 'host'
          ? `the assembler reads ${o.label} as ${h.trial}, not ${was}: ${pickWords(o)}`
          : `${head} reads ${o.label}, and the assembler put ${h.trial} there (nobody chose it): ${pickWords(o)}`;
      } else if (h.as === 'wide') {
        f.why = `${was} does not assemble as ${head} here (its width or alignment may not fit): ${pickWords(o)}`;
      } else {
        f.why = `${was} here does not assemble as ${head}: ${pickWords(o)}`;
      }
      filled.push(f);
    } else if (sub.has(o.label)) {
      const { t, from } = sub.get(o.label);
      operands.push({ slot: o.label, text: t, from: 'sentinel' });
      filled.push({ slot: o.label, text: t, sentinel: true, head: true, why: `${from || head}'s corpus rows print ${t} here` });
    } else if (x) operands.push(x);
  }
  const line = [guard, head, operands.map(x => x.text).join(', ')].filter(Boolean).join(' ');
  return { ...comp, line, operands, filled, dropped, unfinished: filled.some(f => f.placeholder) };
}
// `assembles`; `refused` by one of the assembler's guards (its AssembleError subclasses, the viewer's
// `kind`); `fails` (nothing builds it); `unchecked` (no judge: the oracle or legality layer is down, or a
// failure that names no kind).
function verdictOf(j) {
  // A UR past the measured silicon limit encodes but faults at run time (the assembler's ur_range advisory).
  if (j && j.ok === true && j.ur_range && typeof j.ur_range === 'object')
    return { verdict: 'refused', why: String(j.ur_range.advice || 'a uniform register past the silicon limit').slice(0, 400), class: 'UrRange' };
  // An offline copy has no nvdisasm, so its bytes were checked against our own decode only (`unread`).
  if (j && j.ok === true) return { verdict: 'assembles', sass: typeof j.sass === 'string' ? j.sass : null,
    ...(j.oracle_checked === false ? { unread: true } : {}) };
  const first = j && Array.isArray(j.reasons) && typeof j.reasons[0] === 'string' ? j.reasons[0].trim() : '';
  const head = String((j && j.error) || 'the assembler refused this line').split('\n')[0].trim();
  // A guard's refusal often names its one reason as the error too: said once.
  const why = (head + (first && !head.includes(first) ? ` (${first})` : '')).slice(0, 400);
  const out = { verdict: j && ['refused', 'fails', 'unchecked'].includes(j.kind) ? j.kind : 'unchecked', why };
  if (j && typeof j.class === 'string') out.class = j.class;
  return out;
}
// A line that fails outright (or that an elision guard refuses) is tried again with each repair in turn,
// and the first that assembles wins. Once `live()` is false no further line is asked about.
// tools/atlas_compose_sweep.py replays this loop with the in-process assembler: keep the two alike.
async function settleLine(plan, assemble, live = () => true) {
  const v = await assemble(plan.line);
  // An elision guard's refusal: only a repair that adds an operand can answer it.
  const elided = v.verdict === 'refused' && /^Elided/.test(v.class || '');
  if (v.verdict !== 'fails' && !elided) return { check: v };
  for (const r of plan.repairs || []) {
    if (elided && !r.add) continue;
    if (!live()) break;
    const w = await assemble(r.line);
    if (w.verdict === 'assembles') return { check: { ...w, repaired: true, was: v.why }, repair: r };
  }
  return { check: v };
}
// A corpus row's value, else the form's own register, else a plain value of the slot's kind (never 0x0 or
// 0x1, which respell IMAD); null when the kind has none.
const TRIAL = { R: 'R8', UR: 'UR8', P: 'P1', UP: 'UP1', I: '0x3', FI: '3' };
function trialValue(o, example, ic) {
  if (!o) return null;
  if (example) return example;
  if (/^U?[RP]\d+$/.test(String(o.text || ''))) return o.text;
  if (TRIAL[o.kind]) return TRIAL[o.kind];
  const tpl = ic && ic.KIND_TEMPLATES && ic.KIND_TEMPLATES[o.kind];
  return tpl ? tpl.replace(/\{r\}/g, '8').replace(/\{u\}/g, '8') : null;
}
// What the assembler's canonical spelling says that the composition does not, by the form's slots and the
// composition's own slot assignment: `added` operands it put in (IADD.X's carry-in `, PT`); `moved` registers or
// predicates it reads in another slot (a left-out slot shifted the rest); `fits` false when it built another
// form; `extra` when it prints more operands than the composition holds.
function echoDiff(slots, canonical, form, ic) {
  const out = { fits: true, extra: false, added: [], moved: [] };
  if (!canonical) return out;
  const ops = form.operands.filter(o => !o.never), kinds = ops.map(o => o.kind);
  const toks = ic.splitTop(ic.splitHead(String(canonical).replace(/;\s*$/, '')).rest.replace(/\.reuse\b/g, ''));
  const b = toks.length ? ic.alignSample(toks, kinds) : ops.map(() => null);
  const have = Object.keys(slots || {}).length;
  if (!b) return { ...out, fits: false, extra: toks.length > have };
  // Only the register is compared: a shift puts another one in the slot. Signs, suffixes and modifiers are
  // the assembler's to judge (its canonical-decode gate, eq.rs struct_eq, never returns bytes whose decode
  // differs); what the gate lets through is an elided operand shifting the rest. P7 reads as PT, UP7 as UPT.
  const REG = /^[-!~]*\|?(U?(?:R\d+|RZ|P\d+|PT|PR))((?:\.[A-Z0-9_?]+)*\|?(?:\.[A-Z0-9_?]+)*)$/;
  const regOf = t => {
    const m = String(t).replace(/\.reuse\b/g, '').replace(/\s+/g, '').toUpperCase().match(REG);
    return m ? m[1].replace(/^(U?)P7$/, '$1PT') : null;
  };
  ops.forEach((o, j) => {
    const y = b[j];
    if (y == null) return;
    const x = slots && Object.prototype.hasOwnProperty.call(slots, o.label) ? slots[o.label] : null;
    if (x == null) out.added.push({ slot: o.label, text: y.trim() });
    else if (regOf(x) != null && regOf(y) != null && regOf(x) !== regOf(y)) out.moved.push({ slot: o.label, text: y.trim(), was: x });
  });
  return out;
}
// Whatever form each row is of (IMAD.MOV.U32 prints A and B as RZ); rows that differ give none.
function labelSentinels(head, rows, forms, ic) {
  const seen = new Map();
  for (const e of rows || []) {
    const sh = e && e.sass ? ic.splitHead(e.sass) : null;
    if (!sh || sh.head !== head) continue;
    const toks = ic.splitTop(sh.rest.replace(/\.reuse\b/g, ''));
    for (const f of forms || []) {
      const ops = f.operands.filter(o => !o.never);
      const al = toks.length ? ic.alignSample(toks, ops.map(o => o.kind)) : null;
      if (!al) continue;
      ops.forEach((o, j) => {
        if (al[j] == null) return;
        const t = al[j].trim(), was = seen.get(o.label);
        seen.set(o.label, was === undefined || was === t ? t : null);
      });
      break;
    }
  }
  return new Map([...seen].filter(([, t]) => t != null && SENTINEL_RE.test(t)));
}
// An unfinished line stays unfinished; `fillable` says whether filling it in builds. A repair that left
// a slot for the reader makes the line unfinished too.
function checkOf(v, plan, res, needs) {
  const c = res.check;
  if (!plan.unfinished && !v.unfinished) return c;
  const out = { verdict: 'unfinished', why: needs };
  if (res.repair) out.repaired = true;
  if (c.verdict === 'assembles') out.fillable = true;
  else if (c.verdict !== 'unchecked') {
    // Filled in, it would still not build: refused by an assembler guard, or nothing builds it.
    out.fillable = false;
    out.filledIn = c.verdict;
    out.why = `${needs}; filled in (${plan.line}), ${c.verdict === 'refused' ? 'the assembler refuses it' : 'it does not assemble'}: ${c.why}`;
    if (c.class) out.class = c.class;
  }
  return out;
}
// "D is now 64-bit (2 registers)", "C now reads 64 bits".
function widthNotes(before, after) {
  const n = regs => (regs || []).filter(x => x && (x.kind === 'R' || x.kind === 'UR'))
    .reduce((a, x) => a + Math.max(x.w || 0, x.r || 0), 0);
  const out = [];
  for (const [slot, a] of Object.entries(after)) {
    const b = before[slot];
    if (!b) continue;
    const nb = n(b.regs), na = n(a.regs);
    if (!na || !nb || na === nb) continue;
    const regs = `${na} register${na === 1 ? '' : 's'}`;
    out.push(a.dir === 'w' || a.dir === 'rw' ? `${slot} is now ${32 * na}-bit (${regs})` : `${slot} now reads ${32 * na} bits (${regs})`);
  }
  return out;
}
// 32 hex digits, bit 127 first, as the rest of the viewer spells a word; copied with 0x, which parseHexBlob
// reads as one big-endian number, never as nvdisasm's lo||hi pair.
const WORD_MASK = (1n << 128n) - 1n;
const wordHex = w => (BigInt(w) & WORD_MASK).toString(16).padStart(32, '0');
const wordCopyText = w => '0x' + wordHex(w);
// [short, long].
function wordSource(w, c, f) {
  const witness = f && f.witness_hex ? ` (the form's certified witness is 0x${f.witness_hex})` : '';
  return { assembled: ['assembled from the line', `the assembler's word for ${w.text || 'the line on screen'}`],
    builder: [`built for ${c.head}`, `the builder's word for this combination; its operands are the builder's${witness}`
      + ((w.why || []).length ? `. Not assembled: ${w.why.join('; ')}` : '')],
    witness: ['the form\'s certified witness', 'the builder could not encode this combination: ' + ((w.why || []).join('; ') || 'no reason given')],
    bits: w.by ? [`the word from ${w.by}`, 'these exact bits'] : ['your flipped word', `bit ${w.bit} flipped from the word before it`] }[w.from] || null;
}
function parseWord(s) {
  const t = String(s ?? '').trim().replace(/^0x/i, '');
  return /^[0-9a-fA-F]{1,32}$/.test(t) ? BigInt('0x' + t) : null;
}
// Raw yield 1 cannot be encoded with stall 0 or 12-15 (nvdisasm rejects the word): app.js legalStall.
function legalStall(w) {
  if (((w >> 109n) & 1n) === 0n) return w;
  const st = Number((w >> 105n) & 0xfn);
  return st === 0 || st >= 12 ? (w & ~(0xfn << 105n)) | (1n << 105n) : w;
}
// As the lab's hand-over lays them (app.js applyIcWrites).
function layWrites(w, writes) {
  let x = BigInt(w);
  for (const [wins, v] of writes || []) x = writeWindows(x, wins, v);
  return legalStall(x);
}
// A named scratch register (V_ax, VP_past_n) where InlineCopy.readInline reads one, not after `#`, a backtick or `(`,
// nor after an operand's `!` (a binder's last use), and where the guard holds one (@!VP_done).
const { TOKEN_START, VIRTUAL_ALT, REG_NAME } = globalThis.VregNames;
const NAMED_SCRATCH = new RegExp(TOKEN_START + '(?<![#`(])(?<!(?<!@)!)(?:' + VIRTUAL_ALT + ')' + REG_NAME);
// No binder, scratch register, desc[AUTO] or ??? (a value nvdisasm cannot name). In a frame that reads the line as
// inline (`inline`), a named scratch register counts too, in an operand or the guard, so the Encoding card never sends
// one to the assembler.
const concreteLine = (line, inline = false) => !!line && !INLINE_HINT.test(line) && !/\?\?\?/.test(line)
  && !(inline && NAMED_SCRATCH.test(line));

export { applyRepair, checkOf, composeLine, concreteLine, echoDiff, labelSentinels, layWrites, legalStall,
  parseWord, repairLines, settleLine, trialValue, valueWhy, verdictOf, widthNotes, wordCopyText, wordHex,
  wordSource };
