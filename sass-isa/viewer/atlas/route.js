import '../vreg_names.js';
// The atlas's #arch: routes, register classes, and the evidence rows behind a slot.
import { fmtFull } from './base.js';

// #arch:<sm>/<OP>/m:<pins>/o:<operand kinds and modifiers>/f:<form>[/p:<ptx>|/h:<modifiers>][/hyp:1].
// p: or h: is the PTX bridge's focus ('~' first: by shared lines); hyp:1 turns declared combinations on.
// v: (the Encoding lab's variant) names the form too.
function parseRoute(hash) {
  let raw = String(hash || '').replace(/^#/, '');
  try { raw = decodeURIComponent(raw); } catch (_) { /* keep raw */ }
  const r = { arch: null, op: null, pins: [], ops: [], form: null, ptx: null, head: null, hyp: false };
  for (const p of raw.split('/').filter(Boolean)) {
    if (p.startsWith('arch:')) r.arch = p.slice(5).toLowerCase();
    else if (p.startsWith('m:')) r.pins = p.slice(2).split(',').filter(Boolean);
    else if (p.startsWith('o:')) r.ops = p.slice(2).split(',').filter(Boolean);
    else if (p.startsWith('f:') || p.startsWith('v:')) r.form = p.slice(2);
    else if (p.startsWith('p:')) r.ptx = p.slice(2);
    else if (p.startsWith('h:')) r.head = p.slice(2);
    else if (p.startsWith('hyp:')) r.hyp = p.slice(4) === '1';
    else if (/^[A-Za-z][A-Za-z0-9_]*$/.test(p)) r.op = p.toUpperCase();
  }
  return r;
}
// Keeps = : + @ $ readable, as the resolver's tools/isa_atlas.py _rs_quote does.
const routePart = s => encodeURIComponent(String(s)).replace(/%(3D|3A|2B|40|24)/g, (m, h) => String.fromCharCode(parseInt(h, 16)));
function buildRoute(r) {
  let h = '#arch:' + routePart(r.arch);
  if (!r.op) return h;
  h += '/' + routePart(r.op);
  if (r.pins && r.pins.length) h += '/m:' + r.pins.map(routePart).join(',');
  if (r.ops && r.ops.length) h += '/o:' + r.ops.map(routePart).join(',');
  if (r.form) h += '/f:' + routePart(r.form);
  if (r.ptx) h += '/p:' + routePart(r.ptx);
  else if (r.head != null) h += '/h:' + routePart(r.head);
  if (r.hyp) h += '/hyp:1';
  return h;
}
const { VREG_CLASSES, VREG_ALIASES, TOKEN_START, VIRTUAL_ALT } = globalThis.VregNames;
// Scratch v2: a group is its own index; .x-.w and .0-.7 name members.
const SCRATCH_NAME = new RegExp(TOKEN_START + '(' + VIRTUAL_ALT + ')(\\d+)\\b', 'g');
// Never a parity class (E/O), as vsass.fitting_class; null past the widest (UX holds 5-8 URs).
function scratchClassOf(file, w) {
  let best = null;
  for (const c of VREG_CLASSES) {
    if (c[1] === file && c[2] >= Math.max(1, w || 0) && c[0] !== 'E' && c[0] !== 'O' && (!best || c[2] < best[2])) best = c;
  }
  return best ? best[0] : null;
}
// KernelScope's inline-SASS syntax: a binder, desc[AUTO] or a scratch register.
const INLINE_HINT = new RegExp('\\$\\w|\\bdesc\\[AUTO\\]|' + TOKEN_START + '(?:' + VIRTUAL_ALT + ')\\d+\\b');
const rowsText = n => `${fmtFull(n)} row${n === 1 ? '' : 's'}`;
// A cold SM builds its documents first (tens of seconds); a hung reply must not hold the page.
const RESOLVE_TIMEOUT_MS = 90000;
// One answer's timeout plus the time repairs may take.
const CHECK_TIMEOUT_MS = 6000;
// A timer where there is no page (the node tests).
const nextFrame = fn => (typeof requestAnimationFrame === 'function' ? requestAnimationFrame(fn) : setTimeout(fn, 0));
const TIER_TEXT = { exact: 'exact', reordered: 'reordered', close: 'close', guess: 'a guess',
  op: 'mnemonic only', none: 'not found' };
const TIER_TIP = {
  exact: 'nvdisasm prints this head with operands of these shapes (a line that assembles is the assembler\'s call)',
  reordered: 'the same modifiers, in the order nvdisasm prints them',
  close: 'a synonym, a PTX name, a misspelt modifier, a required token added or one this op does not take left out, or an operand that fits its slot only loosely (not as nvdisasm prints it there)',
  guess: 'more than a spelling fix: operands missing or extra, a tie, a mnemonic typo or a hypothesis. Check it',
  op: 'the mnemonic only: it lists no combination', none: 'no instruction of this SM is close',
};
const REG_MODES = [['binders', 'binders'], ['scratch', 'scratch'], ['literal', 'as written']];
// Row readings kept, and retries of one that failed on the way (a refusal or an old viewer's 404 stands).
const ROW_RW_MAX = 400;
const RW_RETRY_MS = 10000;
const RW_TRIES = 3;
const RW_PENDING = "reading this row's register widths from the viewer…";
const COPY_STYLES = [['line', 'line'], ['block', 'block']];
const SENTINEL_RE = /^!?(?:RZ|URZ|PT|UPT)$/;
// Spacing, a trailing `;` and the comma's space aside.
const sameLine = (a, b) => {
  const n = x => String(x == null ? '' : x).replace(/\s*;\s*$/, '').replace(/\s*,\s*/g, ', ').replace(/\s+/g, ' ').trim();
  return n(a) === n(b);
};
// A classic script the page loads before this module.
const inlineCopy = () => (typeof globalThis !== 'undefined' && globalThis.InlineCopy) || null;
// Not a guess of sass_rw's.
const certainRw = rw => !!(rw && ['rule', 'synth', 'learned'].includes(rw.tier) && !rw.guessed && !rw.unknown
  && rw.spelled !== false && !rw.error);
// An atlas-resolve@1 answer's guard, operands as written and the slot each took in the target's form.
function hostOf(r, context) {
  const t = r && r.target;
  return { context: context || (r && r.context) || 'listing', guard: (r && r.written && r.written.guard) || '',
    written: (r && r.written && r.written.operands) || [],
    ...(t && (t.defaults || t.defaults_error) ? { defaults: {
      head: t.head, form: t.form, slots: t.defaults || [], error: t.defaults_error || null,
      kind: t.defaults_error_kind || 'unchecked' } } : {}),
    slots: t ? (t.slots || []).map(s => ({ i: s.i, slot: s.slot, text: s.text })) : [] };
}
// A token no assembler reads as a value, so a line holding one can never pass for a finished one.
const placeholderToken = label => `<${label}>`;
const PICK_WORDS = { P: 'pick a predicate', UP: 'pick a uniform predicate', R: 'pick a register',
  UR: 'pick a uniform register', I: 'pick an immediate', FI: 'pick a float immediate' };
const pickWords = o => PICK_WORDS[o.kind] || `write ${/^[aeiou]/i.test(o.kind_label || o.kind) ? 'an' : 'a'} ${o.kind_label || o.kind} operand`;
// Each row as the token it prints per printable slot (InlineCopy.alignSample): the head's own examples and
// the form's sample, then rows of `related` heads (nearest first), which share the modifier that decides a
// value (IMAD.SHL.U32's rows speak for IMAD.SHL). A row whose operands do not fit says nothing.
function evidenceOf(head, rows, form, ic, related = []) {
  const kinds = form.operands.filter(o => !o.never).map(o => o.kind);
  const out = [], seen = new Set();
  const take = (h, t) => {
    if (!t) return;
    const sh = ic.splitHead(t);
    if (sh.head !== h) return;
    const toks = ic.splitTop(sh.rest.replace(/\.reuse\b/g, ''));
    const al = toks.length ? ic.alignSample(toks, kinds) : null;
    const key = al && al.join('\u0000');
    if (!al || seen.has(key)) return;
    seen.add(key);
    if (h === head) al.own = true;
    al.head = h;
    out.push(al);
  };
  for (const e of rows || []) take(head, e && e.sass);
  take(head, form.sample);
  for (const r of related) for (const e of r.examples || []) take(r.head, e && e.sass);
  return out;
}
// Heads whose modifiers hold all of c's plus one, or all but one, nearest in rows first.
function relatedHeads(combos, c, form, max = 4) {
  const mine = new Set(c.vals.filter(Boolean));
  const out = [];
  for (const x of combos || []) {
    if (x === c || x.decl || !x.forms || !(form.id in x.forms) || !(x.examples || []).length) continue;
    const t = new Set(x.vals.filter(Boolean));
    const extra = [...t].filter(v => !mine.has(v)).length, gone = [...mine].filter(v => !t.has(v)).length;
    if (extra + gone === 1) out.push(x);
  }
  return out.sort((p, q) => (q.forms[form.id] || 0) - (p.forms[form.id] || 0)).slice(0, max);
}

export { VREG_CLASSES, VREG_ALIASES, CHECK_TIMEOUT_MS, COPY_STYLES, INLINE_HINT, REG_MODES, RESOLVE_TIMEOUT_MS, ROW_RW_MAX, RW_PENDING,
  RW_RETRY_MS, RW_TRIES, SCRATCH_NAME, SENTINEL_RE, TIER_TEXT, TIER_TIP, buildRoute, certainRw, evidenceOf,
  hostOf, inlineCopy, nextFrame, parseRoute, pickWords, placeholderToken, relatedHeads, rowsText, sameLine,
  scratchClassOf };
