// Operand slots: registers, immediates and floats as typed, guards, and edits across layers.
import { el } from './base.js';
import { omDetectAll, spellOperand, writeWindows } from './modsolve.js';
import { inlineCopy, placeholderToken, VREG_CLASSES, VREG_ALIASES } from './route.js';
import '../width_words.js';

const VIRTUAL_CLASSES = VREG_CLASSES.concat([['VP','P',1], ['UVP','UP',1]]);
const OLD_CLASSES = VREG_ALIASES;
const INLINE_AT = new RegExp('^(?:!?(?:' + globalThis.VregNames.alt(globalThis.VregNames.VPRED_CLASSES) + ')\\d+|!(?:UP|P)(?:\\d+|T)|(?:' + globalThis.VregNames.VREG_ALT + ')\\d+|[$!](?:\\$)?[A-Za-z_]\\w*)(?:\\.(?:lo|hi|d[0-3xyzw]|q[01]|[xyzw0-7])(?!\\w))?(?![\\w$])');
const { VPRED_CLASSES, VREG_ALT, VIRTUAL_ALT, REG_NAME, alt } = globalThis.VregNames;
// INLINE_AT and a named scratch register (V_ax, VP_keep), for an inline line's operands only, so a listing line reads as
// before names. After `#`, a backtick or `(` a word is a plan define, a label or a symbol, never a name
// (vsass.name_blocked), so there only INLINE_AT reads; after `!` a name is a binder's last use, as before names.
const INLINE_NAMED_AT = new RegExp('^(?:!?(?:' + alt(VPRED_CLASSES) + ')\\d+|!(?:UP|P)(?:\\d+|T)|(?:' + VREG_ALT + ')\\d+|(?:'
  + VIRTUAL_ALT + ')' + REG_NAME + '|[$!](?:\\$)?[A-Za-z_]\\w*)(?:\\.(?:lo|hi|d[0-3xyzw]|q[01]|[xyzw0-7])(?!\\w))?(?![\\w$])');
const SCRATCH_TOKEN = new RegExp('^(!?)([A-Z]+)(\\d+|' + REG_NAME + ')(?:\\.(lo|hi|d[0-3xyzw]|q[01]|[xyzw0-7]))?$');
// One scratch register as [, `!`, class, number or name, part] (V0, !VP0, VP_keep, Q_y.z), or null. A name after `!` is
// none: `!VP_keep` and `!V_ax` are binders' last uses, as before names.
function scratchToken(raw) {
  const m = SCRATCH_TOKEN.exec(raw);
  return m && m[1] && !/^\d/.test(m[3]) ? null : m;
}
// The hover on a binder's field: inline SASS's width rule (KernelScope's bind_core._check_operand_widths).
export const BINDER_WIDTH_HELP = 'A binder or scratch register must match the operand\'s width. .x to .w (also .0 to .3) are 32-bit parts, and .0 to .7 those of a 256-bit value; .d0 to .d3 (or .dx to .dw) are 64-bit parts; .q0 and .q1 are the 128-bit parts of a 256-bit value; .lo and .hi are the bottom and top halves of its width. V0, D0, Q0 and X0 are separate registers, never parts of each other. With force, a mismatch takes the bits starting at that register, with a note.';
// A binder part as (first register, register count), from its modifier and the binder's width in registers (null when unknown).
function binderPart(sub, width) {
  if (!sub) return [0, width];
  if (sub === 'lo' || sub === 'hi') {
    if (width == null) return [null, null];
    return width % 2 ? null : [sub === 'lo' ? 0 : width / 2, width / 2];
  }
  const m = /^([dq])([0-3xyzw])$/.exec(sub);
  if (m) {
    const size = m[1] === 'd' ? 2 : 4, k = /\d/.test(m[2]) ? +m[2] : 'xyzw'.indexOf(m[2]);
    return [k * size, size];
  }
  return [/\d/.test(sub) ? +sub : 'xyzw'.indexOf(sub), 1];
}
// The width rule: this spelling names exactly ``count`` registers of a value of ``width`` (null when unknown).
function partFits(sub, width, count) {
  const part = binderPart(sub, width);
  if (!part) return false;
  const [offset, size] = part;
  // A .d or .q part is smaller than its value: the whole is written bare.
  if (/^[dq]/.test(sub || '') && width != null && width <= size) return false;
  // An operand of 3, 5, 6 or 7 registers has no group of its own: the smallest group that holds it spells it.
  const fits = size == null || count === size || (![1, 2, 4, 8].includes(count) && size === 1 << Math.ceil(Math.log2(count)));
  return fits && (width == null || offset == null || offset + size <= width);
}
function inlineRegister(raw, bank, count, context) {
  if (/^!(?:UP|P)(?:[0-6]|T)$/.test(raw)) return raw.slice(1).startsWith(bank) && (bank === 'P' || bank === 'UP');
  const m = scratchToken(raw);
  if (m) {
    const cls = VIRTUAL_CLASSES.find(c => c[0] === (OLD_CLASSES[m[2]] || m[2]));
    if (!cls || cls[1] !== bank || m[1] && bank !== 'P' && bank !== 'UP') return false;
    if (cls[2] === 1 && m[4]) return false;     // a one-register class has no parts
    return partFits(m[4], cls[2], count);
  }
  const b = /^[$!](?:\$)?([A-Za-z_]\w*)(?:\.(lo|hi|d[0-3xyzw]|q[01]|[xyzw0-7]))?$/.exec(raw);
  if (!b) return false;
  const binding = (context.bindings || []).find(x => x.name === b[1]);
  if (!binding) return false;
  return partFits(b[2], binding.width, count);
}
// The build's width rule on a binder or scratch register typed into an inline line's register field (WidthWords, the
// browser copy of kerneltools.vsass_widths): {why, note}, or null when this tool cannot judge it (no such binder,
// a binder of unknown width, another register file) and the field's own range is the answer.
function inlineJudgement(raw, p, want = p.field.count) {
  const ctx = p.inline || {};
  if (p.bank !== 'R' && p.bank !== 'UR') return null;          // a predicate has no width
  // the scratch registers of the row as it will read, with this field's value replaced
  const at = p.src ? new RegExp(`(?<![\\w$.!])${p.src.replace(/[$.*+?^{}()|[\]\\]/g, '\\$&')}(?!\\w)`) : null;
  const row = at ? String(ctx.row || '').replace(at, raw) : String(ctx.row || '');
  const base = { want, access: p.dir === 'w' ? 'w' : 'r', opcode: ctx.opcode || '', roots: ctx.roots,
    forcing: !!ctx.force, taken: globalThis.WidthWords.scratchTaken(row), inAddress: !!p.inAddress };
  if (!base.opcode) return null;
  const v = scratchToken(raw);         // numbered or named (D1, D_addr)
  if (v) {
    const cls = VIRTUAL_CLASSES.find(c => c[0] === (OLD_CLASSES[v[2]] || v[2]));
    if (!cls || cls[1] !== p.bank || v[1]) return null;
    return globalThis.WidthWords.judge({ ...base, shown: raw, base: v[2] + v[3], n: cls[2], sub: v[4] || null, scratch: cls[1] });
  }
  const b = /^[$!](?:\$)?([A-Za-z_]\w*)(?:\.(lo|hi|d[0-3xyzw]|q[01]|[xyzw0-7]))?$/.exec(raw);
  const binding = b && (ctx.bindings || []).find(x => x.name === b[1]);
  if (!binding || binding.width == null) return null;
  return globalThis.WidthWords.judge({ ...base, shown: raw, base: '$' + b[1], n: binding.width, sub: b[2] || null });
}
// The group that holds w registers: an operand of 3, 5, 6 or 7 takes the next power of two.
const groupOf = w => { let g = 1; while (g < w) g *= 2; return g; };
function registerChoices(p, context) {
  const fits = value => inlineRegister(value, p.bank, p.field.count, context);
  const used = (context.used || []).filter(fits).map(t => t.replace(/^(!?)([A-Z]+)(?=\d)/, (_, neg, cls) => neg + (OLD_CLASSES[cls] || cls)));
  const bound = (context.bindings || []).map(x => '$' + x.name).filter(fits);
  // only the class as wide as the field: a wider one bare is refused (V0, D0 and Q0 are separate registers)
  const fresh = VIRTUAL_CLASSES.filter(c => c[1] === p.bank && c[2] === groupOf(p.field.count)).map(c => {
    let n = 0;
    const taken = new Set((context.used || []).map(t => t.replace(/^([A-Z]+)(\d+).*$/, (_, k, id) => (OLD_CLASSES[k] || k) + id)));
    while (taken.has(c[0] + n)) n++;
    return c[0] + n;
  });
  const min = firstReg(p.field);
  const physical = Array.from({length: Math.floor((p.field.max + 1 - p.field.count - min) / p.field.align) + 1}, (_, n) => p.bank + (min + n * p.field.align));
  return [...new Set([...used, ...bound, ...fresh, ...physical, ...(p.field.zero ? [p.field.zero] : [])])];
}

// An operand is edited in its parts, never as free text, because free text "fixed" input into something
// worse. Each part is a field of the form's own: a register number (all ones is the zero register; 7 = PT), a
// value from the schema's table (S2R's special registers), or an immediate within its field, in steps of its
// scale. The chips own the modifiers; binders, scratch, placeholders and the fields the atlas document marks
// `fixed` (a table or an offset the editor cannot type) are left to the Encoding card's bits. A value that does
// not fit is refused with why, never clamped, rounded or respelled.
const ZERO_REG = { R: 'RZ', UR: 'URZ', P: 'PT', UP: 'UPT' };
// the template kinds spelled without brackets (vsass_widths._BARE_TEMPLATES)
const TEMPLATE_BARE = new Set(['RI', 'URI', 'RURI', 'RUR']);
const REG_AT = /^(UR|UP|R|P)(\d+|Z|T)(?![\w$])/;
const IMM_AT = /^(0x[0-9a-fA-F]+|\d+)(?![\w.])/;
const FLOAT_RE = /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i;
const widthOf = bits => (bits || []).reduce((n, b) => n + (b[1] || 0), 0);
// The lowest and highest plain index, the zero register's name and the span (`count`: a 64-bit operand is a
// pair) with its alignment (a pair starts even, 3-4 registers at a multiple of 4). `ur`: the highest uniform
// register silicon has (ur_silicon): an 8-bit UR field encodes UR80 to UR254, which fault at run time. `s`: the
// field's `base` (its 0 prints as UR1), `nozero` (all ones has no name) and `lockstep` (another operand prints a
// register from its window) from the atlas document.
function regField(kind, bits, count = 1, ur = null, s = null) {
  const w = widthOf(bits), iw = kind === 'P' || kind === 'UP' ? Math.min(w, 3) : w;
  const n = kind === 'P' || kind === 'UP' ? 1 : Math.max(1, count | 0), base = (s && s.base) || 0;
  // a group with no zero register to run into: not edited here
  if (!ZERO_REG[kind] || iw < 1 || (s && s.nozero && n > 1)) return null;
  const urMax = ur != null && typeof ur === 'object' ? ur.max : ur;
  const fieldMax = 2 ** iw - 2, silicon = kind === 'UR' && urMax != null && urMax < fieldMax;
  const f = { min: base, max: silicon ? urMax : fieldMax, fieldMax, silicon, zero: s && s.nozero ? null : ZERO_REG[kind], width: iw,
    count: n, align: 2 ** Math.ceil(Math.log2(n)) };
  if (silicon && ur.says) f.says = ur.says;
  if (s && s.lockstep) f.lockstep = s.lockstep;
  return f;
}
// The lowest register a field's group may start at: its base, rounded up to the group's alignment.
function firstReg(f) {
  return Math.ceil((f.min || 0) / f.align) * f.align;
}
// Whether text prints a register of that bank (UR5, URZ), not one inside a longer name.
function printsReg(bank, text) {
  return new RegExp(`(?<![\\w$.])${bank}(\\d+|Z)(?![\\w$])`).test(text);
}
// Whether a register part whose window another operand prints counted from another offset (`lockstep`) puts that
// one at all ones, its zero register, which an address leaves out (`[0x2], URZ`). No part: its own was left out.
function partnerAtTop(p) {
  return !p || !!p.zero || p.n == null || p.n + p.field.lockstep.delta > p.field.fieldMax;
}
// This arch's own limit when measured here, else those of the arches that were (sm_121a shares the
// 8-bit field, unmeasured). {who, where, tail}
function urSays(ur, arch) {
  const on = (ur && ur.measured_on) || [];
  if (!on.length || !arch || on.includes(arch)) {
    return { who: 'silicon has', where: arch && on.length ? ` (measured on ${arch})` : '', tail: 'it faults when the kernel runs' };
  }
  const list = on.length > 1 ? `${on.slice(0, -1).join(', ')} and ${on[on.length - 1]}` : on[0];
  return { who: `${list} ${on.length > 1 ? 'have' : 'has'}`, where: ` (measured there; ${arch} was not, and shares their 8-bit field)`,
    tail: 'it faulted there when the kernel ran' };
}
// Where the schema does not say the signedness, only values both readings print alike (0 to half the field).
// `scale`: the field counts in steps of it (0x40 in a field scaled by 32 is 2), so lo, hi and `step` are as printed.
function immField(bits, signed, scale = 1) {
  const w = widthOf(bits);
  if (!w) return null;
  const W = BigInt(w), step = BigInt(scale || 1);
  return { width: w, signed, step, lo: (signed === false || signed == null ? 0n : -(1n << (W - 1n))) * step,
    hi: (signed === false ? (1n << W) - 1n : (1n << (W - 1n)) - 1n) * step };
}
const hexOf = v => (v < 0n ? '-0x' + (-v).toString(16) : '0x' + v.toString(16));
// 32 bits an f32, or an f64's high half where the schema says so (DADD's); 16 bits an f16, or a bf16 where
// the head prints BF16. null: no format this editor writes.
function floatFormat(o, headToks) {
  const w = widthOf(o.bits);
  if (w === 32) return o.double_hi ? { name: 'an f64 (its high 32 bits)', exp: 11, man: 20 } : { name: 'an f32', exp: 8, man: 23 };
  if (w === 16) return [...(headToks || [])].some(t => /^BF16/.test(t)) ? { name: 'a bf16', exp: 8, man: 7 } : { name: 'an f16', exp: 5, man: 10 };
  return null;
}
// {ok}, {ok: false, max} past its range, or {ok: false, near: [lo, hi]} between two of its values.
function floatFits(x, f) {
  if (x === 0) return { ok: true };
  const bias = 2 ** (f.exp - 1) - 1, max = (2 - 2 ** -f.man) * 2 ** bias, a = Math.abs(x);
  if (!(a <= max)) return { ok: false, max };
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e -= 1; else if (2 ** (e + 1) <= a) e += 1;
  e = Math.max(e, 1 - bias);
  const ulp = 2 ** (e - f.man), q = a / ulp;
  if (Number.isInteger(q)) return { ok: true };
  const sg = Math.sign(x);
  return { ok: false, near: [Math.floor(q) * ulp * sg, Math.ceil(q) * ulp * sg].sort((u, v) => u - v) };
}
// ±digits × 10^exp without leading or trailing zeros; `unit`: the power of ten of the last digit as written.
function decimalParts(s) {
  const m = /^([-+]?)(\d*)\.?(\d*)(?:e([-+]?\d+))?$/i.exec(s);
  const all = (m[2] + m[3]).replace(/^0+/, ''), d = all.replace(/0+$/, ''), unit = +(m[4] || 0) - m[3].length;
  return { neg: m[1] === '-', digits: d || '0', exp: d ? unit + (all.length - d.length) : 0, unit };
}
// x's exact value, or x rounded to s's digits as a printer writes it (nvdisasm's 1.4012984643248170709e-45).
// 1.0000000000000001 is 1 in a double, but not 1: it is refused.
function spellsExactly(s, x) {
  const dv = new DataView(new ArrayBuffer(8));
  dv.setFloat64(0, x);
  const hi = dv.getUint32(0), be = (hi >>> 20) & 0x7ff, e = be ? be - 1075 : -1074;
  let m = (BigInt(hi & 0xfffff) << 32n) | BigInt(dv.getUint32(4));
  if (be) m |= 1n << 52n;
  const v = decimalParts((x < 0 ? '-' : '') + (e >= 0 ? m << BigInt(e) : m * 5n ** BigInt(-e)) + 'e' + Math.min(e, 0)), t = decimalParts(s);
  if (t.neg !== v.neg) return false;
  const c = Math.min(t.exp, v.exp, t.unit), p = k => 10n ** BigInt(k);
  const tv = BigInt(t.digits) * p(t.exp - c), vv = BigInt(v.digits) * p(v.exp - c);
  return 2n * (tv > vv ? tv - vv : vv - tv) <= p(t.unit - c);
}
// After a register, its own + or -.
const spellImm = p => (p.unprinted && p.v === 0n ? '' : p.sep ? (p.v < 0n ? '-' : '+') + hexOf(p.v < 0n ? -p.v : p.v) : hexOf(p.v));
// [{t: 'text', s} | {t: 'reg', bank, n, zero, field} | {t: 'imm', v, sep, unprinted, field} | {t: 'enum', name,
// values} | {t: 'float', s}]; `editable` when a part is not text, else `why`. `blank`: the slot holds a
// placeholder, so the form's own spelling is the template and every value starts empty. `counts`:
// registers spanned per bank ({R: 2}: a pair); a bank with several fields must hold one register each.
function editParts(o, text, blank = false, counts = {}, headToks = null, ur = null, inline = null) {
  const t = String(blank ? o.text : text ?? '');
  const none = why => ({ parts: [{ t: 'text', s: t }], editable: false, why });
  if (o.fixed) return none(`${o.label}'s value is scaled or offset in its field: flip its bits in the Encoding card`);
  if (o.values && o.values.length) {
    const names = [...new Set(o.values.map(x => x[1]).filter(n => !/^\?\?\?/.test(n)))], ic = inlineCopy();
    if (!names.length) return none(`${o.label} has no value the decoder names: flip its bits in the Encoding card`);
    if (blank || names.includes(t)) return { parts: [{ t: 'enum', name: blank ? null : t, values: names }], editable: true };
    // Another text starts with nothing picked, over the names the slot's kind takes; not one with a modifier
    // (!P0, P0.reuse: a pick would drop it) or a binder.
    const keeps = (inline ? INLINE_NAMED_AT : INLINE_AT).test(t) || /^[-!~|]|\.reuse$/.test(t) || names.some(n => n && t.startsWith(n + '.')) || (t.includes('.') && !names.some(n => n.includes('.')));
    const open = keeps ? [] : names.filter(n => n && (!ic || ic.tokenFits(n, o.kind)));
    return open.length ? { parts: [{ t: 'enum', name: null, values: open }], editable: true } : none(`${t} is none of the ${names.length} values ${o.label} takes`);
  }
  if (o.kind === 'FI' && !(o.subs && o.subs.length)) {
    const fmt = floatFormat(o, headToks);
    if (!fmt) return none(`${o.label}'s float has no format this editor writes: flip its bits in the Encoding card`);
    if (!blank && !FLOAT_RE.test(t)) return none(`${t} is not a number this editor writes: flip its bits in the Encoding card`);
    return { parts: [{ t: 'float', s: blank ? '' : t, fmt }], editable: true };
  }
  const regs = { R: [], UR: [], P: [], UP: [] }, imms = [];
  const fields = o.subs && o.subs.length ? o.subs : [o];
  for (const s of fields) {
    // Several fields of one bank that span more than one register each are not told apart.
    const nb = fields.filter(x => x.kind === s.kind && !x.fixed).length, c = counts[s.kind] || 1;
    if (ZERO_REG[s.kind]) regs[s.kind].push(s.fixed || (nb > 1 && c > nb) ? null : regField(s.kind, s.bits, nb > 1 ? 1 : c, ur, s));
    else if (s.kind === 'I') imms.push(s.fixed ? null : immField(s.bits, s.signed, s.scale));
  }
  const parts = [], seen = { R: 0, UR: 0, P: 0, UP: 0 };
  // The register slots' banks in the operand text's order. The schema lists a template's sub-fields in encoding
  // order (desc[UR][RI] as R, UR, I), so the template's own spelling gives the text's order
  // (vsass_widths._template_files). A binder or scratch name says no bank, so it tries the bank of the slot it sits
  // in first, and another bank only when that one refuses it. `slot` counts the slots the text has filled so far,
  // AUTO (inline SASS's descriptor) among them.
  const kinds = /\[/.test(o.kind || '') || TEMPLATE_BARE.has(o.kind)
    ? String(o.kind).replace(/^[a-z]+/, '').match(/UR|R/g) || [] : fields.filter(s => ZERO_REG[s.kind]).map(s => s.kind);
  let slot = 0;
  // The register at `at` opens a global address bracket, never desc[...]'s own (vsass_widths.starts_address, on the
  // operand's own text).
  const atAddress = (at, tok) => !!inline && globalThis.WidthWords.startsAddress(`${inline.opcode || ''} ${t}`, at + String(inline.opcode || '').length + 1, tok.length);
  // the address register a `.64` may follow: an R base, and not one the operand already writes `.64` after (that
  // suffix is the operand's own text)
  const takes64 = (at, tok, bank) => bank === 'R' && atAddress(at, tok) && !t.startsWith('.64', at + tok.length);
  let nImm = 0, i = 0, lit = '';
  const flush = () => { if (lit) { parts.push({ t: 'text', s: lit }); lit = ''; } };
  while (i < t.length) {
    const prev = i ? t[i - 1] : '', rest = t.slice(i);
    // AUTO fills its slot's field too, so a later name of that bank takes the next one
    if (inline && !/[\w$.!]/.test(prev) && /^AUTO(?![\w$])/.test(rest)) {
      const k = kinds[slot++];
      if (k && seen[k] < regs[k].length) seen[k]++;
      lit += 'AUTO'; i += 4; continue;
    }
    const vm = inline && !/[\w$.!]/.test(prev) && (/[#`(]/.test(prev) ? INLINE_AT : INLINE_NAMED_AT).exec(rest);
    if (vm) {
      const next = kinds[slot++];
      const bank = [next, ...Object.keys(regs)].find(k => k && seen[k] < regs[k].length && inlineRegister(vm[0], k, regs[k][seen[k]]?.count || 1, inline));
      const f = bank && regs[bank][seen[bank]++];
      if (f) { flush(); parts.push({t:'reg', bank, n:null, zero:false, field:f, src:vm[0], raw:vm[0], inline, dir:o.dir, inAddress:atAddress(i, vm[0]), takes64:takes64(i, vm[0], bank)}); }
      else lit += vm[0];
      i += vm[0].length; continue;
    }
    const m0 = !/[\w$.]/.test(prev) && REG_AT.exec(rest);
    // A letter after the bank names its zero register only as the decoder spells it: RT, PZ are no register.
    const m = m0 && (/^\d+$/.test(m0[2]) || m0[1] + m0[2] === ZERO_REG[m0[1]]) ? m0 : null;
    if (m) {
      slot++;
      // a zero register where its field has none stays text
      const f = regs[m[1]][seen[m[1]]++];
      if (f && (f.zero || /^\d+$/.test(m[2]))) { flush(); parts.push({ t: 'reg', bank: m[1], n: /^\d+$/.test(m[2]) ? +m[2] : null, zero: !/^\d+$/.test(m[2]), field: f, src: m[0], inline, dir: o.dir, inAddress: inline ? atAddress(i, m[0]) : false, takes64: inline ? takes64(i, m[0], m[1]) : false }); }
      else lit += m[0];
      i += m[0].length;
      continue;
    }
    // + or - after a term (R4+0x10) is the line's sign; a leading - is the number's. The digits of a value the decoder
    // has no name for (`???255`) are that value's, not a number.
    const sign = (rest[0] === '+' || rest[0] === '-') && IMM_AT.test(rest.slice(1)) ? rest[0] : '';
    const n = (sign || !/[\w$.?]/.test(prev)) && IMM_AT.exec(rest.slice(sign.length));
    if (n) {
      const f = imms[nImm++], src = sign + n[0];
      if (f) {
        flush();
        const mag = BigInt(n[1]);
        // "+-0x40" (nvdisasm's): the + is the line's, the - the number's.
        parts.push({ t: 'imm', v: sign === '-' ? -mag : mag, sep: !!sign && i > 0 && !/[+-]/.test(prev), field: f, src });
      } else lit += src;
      i += src.length;
      continue;
    }
    lit += t[i++];
  }
  flush();
  // A text holding more or fewer of a kind than the form's fields is not the form's spelling: none of that kind is edited.
  const unmap = p => Object.assign(p, { t: 'text', s: p.src });
  for (const bank of Object.keys(regs)) if (seen[bank] && seen[bank] !== regs[bank].length) parts.filter(p => p.t === 'reg' && p.bank === bank).forEach(unmap);
  // nvdisasm leaves a zero offset out of an address: its field stands where it would print, before the last bracket closes.
  const k = parts.findLastIndex(p => p.t === 'text' && p.s.includes(']')), s = k > 0 ? parts[k].s : '', at = s.lastIndexOf(']');
  if (imms.length === nImm + 1 && imms[nImm] && at >= 0 && /^(\.\w+)*$/.test(s.slice(0, at)) && Object.keys(regs).every(b => !seen[b] || seen[b] === regs[b].length)) {
    const zero = { t: 'imm', v: 0n, sep: true, unprinted: true, field: imms[nImm++], src: '' };
    parts.splice(k, 1, ...[{ t: 'text', s: s.slice(0, at) }, zero, { t: 'text', s: s.slice(at) }].filter(p => p.s !== ''));
  }
  if (nImm && nImm !== imms.length) parts.filter(p => p.t === 'imm').forEach(unmap);
  if (blank) for (const p of parts) if (p.t === 'reg' || (p.t === 'imm' && !p.unprinted)) Object.assign(p, { n: null, v: null, zero: false, blank: true });
  return parts.some(p => p.t !== 'text') ? { parts, editable: true }
    : none(/\$|\bV\d|VP\d|<\w+>/.test(t) ? `${t} is not a register number: rename it in the __sass__ source` : `${o.label} holds no register or number its fields name`);
}
function spellParts(parts) {
  const out = parts.map(p => (p.t === 'text' ? p.s : p.t === 'reg' ? (p.raw ?? (p.zero ? p.field.zero : p.bank + p.n))
    : p.t === 'imm' ? spellImm(p) : p.t === 'enum' ? p.name : p.s));
  // A left-out register prints nothing at its zero register, nor its suffix, nor the + that joins it ([R0.U32+UR2] is [UR2]);
  // an offset alone prints its 0 (c[0x3][R0] is c[0x3][0x0]).
  parts.forEach((p, i) => {
    if (!leftOut(p) || !p.zero) return;
    let j = i + 1;
    const is = t => j < parts.length && parts[j].t === t;
    out[i] = '';
    if (is('text')) out[j] = out[j].replace(/^(\.\w+)+/, '');
    if (is('text') && !out[j]) j++;
    if (i && out[i - 1].endsWith('+')) out[i - 1] = out[i - 1].slice(0, -1);
    else if (is('text')) out[j] = out[j].replace(/^\+/, '');
    else if (is('imm') && parts[j].sep) out[j] = spellImm({ ...parts[j], sep: false, unprinted: false });
  });
  return out.join('');
}
const REG_IN = /(?<![\w$.])(UR|R)(\d+|Z)(?![\w$])/g;
// The register fields that hold RZ or URZ in the word of an operand whose text leaves one of them out: an address prints
// fewer registers than it has. A text that prints a value with no name (`???255` under a 64-bit address) opens no box,
// and a field counted from a base has no register 0 to put back (leftOutParts).
function leftOutFields(o, text, word) {
  if (text.includes('???')) return [];
  const printed = [...text.matchAll(REG_IN)].map(m => m[1]), own = k => (o.subs || []).filter(s => s.kind === k && !s.fixed && !s.nozero && !s.base);
  const zero = s => writeWindows(word, s.bits, -1n) === word;
  return ['R', 'UR'].some(k => printed.filter(p => p === k).length < own(k).length && own(k).some(zero))
    ? ['R', 'UR'].flatMap(k => own(k).filter(zero)) : [];
}
// The operand of line `a` that prints `text` (whichever zero terms either spells: [UR16+0x0] is [UR16], [URZ+0x80] is [0x80]),
// as line `b` prints it; null when the two differ anywhere else.
function operandIn(a, b, text) {
  const ic = inlineCopy(), x = ic && ic.lexLine(a), y = ic && ic.lexLine(b);
  if (!x || !y || x.head !== y.head || x.guard !== y.guard || x.operands.length !== y.operands.length) return null;
  const bare = s => s.replace(/\s+/g, '').replace(/\+?-/g, '+-').replace(/\[([^\]]*)\]/g,
    (_, terms) => `[${terms.split('+').filter(t => !/^(|U?RZ(\.\w+)*|0x0)$/.test(t)).join('+')}]`);
  const other = x.operands.flatMap((s, i) => (s === y.operands[i] ? [] : [i]));
  return other.length === 1 && bare(x.operands[other[0]]) === bare(text) ? y.operands[other[0]] : null;
}
// The parts of an operand as it prints with register 0 where `text` leaves out RZ or URZ: those registers are put back to
// it, and `unprinted`. null when the two are not one operand, when none is left out, or when nothing would be left in a bracket.
function leftOutParts(parts, text) {
  const printed = [...text.matchAll(REG_IN)];
  for (const p of parts) {
    if (p.t !== 'reg') continue;
    const m = printed[0], own = !!m && m[1] === p.bank && (m[2] === 'Z' ? p.zero || p.n === 0 : +m[2] === p.n);
    if (own) printed.shift(); else if (p.n !== 0) return null;
    if (!own || m[2] === 'Z') Object.assign(p, { n: null, zero: true, unprinted: !own });
  }
  return printed.length || !parts.some(leftOut) || spellParts(parts).includes('[]') ? null : parts;
}
function leftOut(p) { return p.t === 'reg' && !!p.unprinted; }
// {ok, part} or {ok: false, why}: refused, never fixed.
function checkPart(p, raw, label) {
  const s = String(raw ?? '').trim();
  if (p.t === 'reg') {
    // A binder or scratch register the width rule judges, first: the build's own sentence, or force's leave. A
    // global address register written `.64` (the advice for a 64-bit value there) is a pair. What the rule cannot
    // judge here (a binder of unknown width, no head yet) falls to the field's own fit.
    const pair = p.inline && p.takes64 && globalThis.WidthWords.pairsWith64(p.inline.opcode || '') && /^(.+)\.64$/.exec(s);
    const judged = !p.inline || !INLINE_NAMED_AT.test(s) ? null : pair ? inlineJudgement(pair[1], p, 2) : inlineJudgement(s, p);
    if (judged && !judged.why) return {ok:true, part:{...p, raw:s, blank:false, zero:false}};
    if (judged) return { ok: false, why: `${label}: ${judged.why}` };
    if (p.inline && inlineRegister(s, p.bank, p.field.count, p.inline))
      return {ok:true, part:{...p, raw:s, blank:false, zero:false}};
    const f = p.field, min = f.min || 0, or = f.zero ? `, or ${f.zero}` : '';
    const first = firstReg(f), starts = `${p.bank}${first}, ${p.bank}${first + f.align}, … ${p.bank}${Math.floor((f.max + 1 - f.count) / f.align) * f.align}`;
    const range = f.count > 1 ? `${starts}${or}` : `${p.bank}${min} to ${p.bank}${f.max}${or}`;
    if (f.zero && s === f.zero) return { ok: true, part: Object.assign({}, p, { zero: true, n: null, raw:undefined, blank: false }) };
    if (!s) return { ok: false, why: `${label}: pick a register (${range})` };
    const digits = p.inline && s.startsWith(p.bank) ? s.slice(p.bank.length) : s;
    if (!/^\d+$/.test(digits)) return { ok: false, why: `${label}: ${s} does not fit this ${p.bank} operand (${range})` };
    const n = +digits;
    // below the base, or all ones where it has no name: no register this field prints
    if (n < min || (!f.zero && n === (f.fieldMax ?? f.max) + 1)) return { ok: false, why: `${label}: ${p.bank}${n} does not fit this ${p.bank} operand (${range})` };
    if (n === (f.fieldMax ?? f.max) + 1) return { ok: false, why: `${label}: ${p.bank}${n} is ${f.zero} to the assembler: press ${f.zero}` };
    if (n > (f.fieldMax ?? f.max)) return { ok: false, why: `${label}: ${p.bank}${n} is past its ${f.width}-bit field (${range})` };
    if (n > f.max) {
      const u = f.says || urSays();
      return { ok: false, why: `${label}: ${p.bank}${n} encodes, but ${u.who} ${p.bank}0 to ${p.bank}${f.max} only${u.where}: ${u.tail} (${range})` };
    }
    // A group of registers: aligned, and all of it below the zero register.
    if (f.count > 1) {
      const last = Math.floor((f.max + 1 - f.count) / f.align) * f.align;
      const what = `a ${32 * f.count}-bit ${p.bank} operand (${f.count} registers)`;
      if (n % f.align) return { ok: false, why: `${label}: ${p.bank}${n} cannot start ${what}: it starts at a multiple of ${f.align} (${starts})` };
      if (n > last) return { ok: false, why: `${label}: ${p.bank}${n} to ${p.bank}${n + f.count - 1} runs into ${f.zero}: ${what} starts by ${p.bank}${last}` };
    }
    return { ok: true, part: Object.assign({}, p, { n, raw:undefined, zero: false, blank: false }) };
  }
  if (p.t === 'imm') {
    const f = p.field, range = `${hexOf(f.lo)} to ${hexOf(f.hi)}`;
    if (!s) return { ok: false, why: `${label}: type a number (${range})` };
    const m = /^([-+]?)(0x[0-9a-f]+|\d+)$/i.exec(s);
    if (!m) return { ok: false, why: `${label}: ${s} is not a whole number (0x10, 16 or -0x8)` };
    const v = (m[1] === '-' ? -1n : 1n) * BigInt(m[2].toLowerCase());
    // A value off the scale prints in neither reading, so it is refused for that first.
    const step = f.step || 1n;
    if (v % step) return { ok: false, why: `${label}: ${s} does not fit its field: it takes a multiple of ${step} (${range})` };
    if (v < f.lo || v > f.hi) return { ok: false, why: f.signed == null && v >= -(f.hi + step) && v <= 2n * f.hi + step
      ? `${label}: the schema does not say whether its field is signed, so ${s} could read two ways: ${range} reads the same either way`
      : `${label}: ${s} is past its ${f.width}-bit field (${range})` };
    return { ok: true, part: Object.assign({}, p, { v, blank: false }) };
  }
  if (p.t === 'enum') {
    if (!p.values.includes(s)) return { ok: false, why: `${label}: pick one of its ${p.values.length} values` };
    return { ok: true, part: Object.assign({}, p, { name: s }) };
  }
  if (p.t === 'float') {
    if (!FLOAT_RE.test(s)) return { ok: false, why: `${label}: ${s || 'nothing'} is not a number (1.5, -0.25, 3e-2)` };
    // Checked before JS rounds it: past the double's range it is INF, and 1e-400 becomes 0.
    const x = Number(s), name = p.fmt ? p.fmt.name : 'a float';
    if (!Number.isFinite(x)) return { ok: false, why: `${label}: ${s} is past ${name}'s range` + (p.fmt ? ` (±${floatFits(Infinity, p.fmt).max})` : '') };
    if (x === 0 && !/^[-+]?(0+\.?0*|\.0+)(e[-+]?\d+)?$/i.test(s)) {
      return { ok: false, why: `${label}: ${s} is not 0, and too small for ${name}: it would encode as 0` };
    }
    // Past the format's range it would be INF; between two of its values the assembler would round it.
    const fit = p.fmt ? floatFits(x, p.fmt) : { ok: true };
    if (!fit.ok && fit.max != null) return { ok: false, why: `${label}: ${s} is past ${p.fmt.name}'s range (±${fit.max})` };
    if (!fit.ok) return { ok: false, why: `${label}: ${s} is no ${p.fmt.name.replace(/^an? /, '')} value: the nearest are ${fit.near[0]} and ${fit.near[1]}` };
    // More digits than a double holds, rounded by JS onto a value of the format.
    if (x !== 0 && !spellsExactly(s, x)) return { ok: false, why: `${label}: ${s} is no ${name.replace(/^an? /, '')} value: the nearest is ${x}` };
    return { ok: true, part: Object.assign({}, p, { s }) };
  }
  return { ok: true, part: p };
}
// None, P0-P6, !P0-!P6 and !PT (never runs); @PT is no guard. The bank is the form's guard file (`bank`: a
// uniform instruction's is UP), else the guard on screen's; one outside the list (scratch @VP0) is kept.
function guardChoices(cur, bank = null, inline = null) {
  bank = bank === 'UP' || bank === 'P' ? bank : /^@!?UP/.test(cur || '') ? 'UP' : 'P';
  const out = [''];
  for (const neg of ['', '!']) for (let k = 0; k < 8; k++) if (k < 7 || neg) out.push(`@${neg}${bank}${k === 7 ? 'T' : k}`);
  if (inline) {
    const cls = bank === 'UP' ? 'UVP' : 'VP';
    const used = (inline.used || []).filter(t => new RegExp(`^!?${cls}\\d+$`).test(t));
    let n = 0;
    while (used.some(t => t.replace(/^!/, '') === cls + n)) n++;
    out.unshift(...used.map(t => '@' + t), '@' + cls + n, '@!' + cls + n);
  }
  if (cur && !out.includes(cur)) out.push(cur);
  return out;
}
function clauseOn(cl, toks) {
  const has = t => !!toks && toks.has(t);
  return cl.print.some(has) ? true : cl.hide.some(has) ? false : cl.bare;
}
// `value`, or where that depends on the word (HFMA2's Pd: P0 without .RELU, PT with it) the first of `fills`
// whose clauses hold; null where the page cannot tell or none holds.
function fillOf(h, toks) {
  if (!Array.isArray(h.fills) || !h.fills.length) return h.value != null ? h.value : null;
  for (const f of h.fills) {
    if (!Array.isArray(f.when)) return null;
    let on = true;
    for (const cl of f.when) {
      const v = clauseOn(cl, toks);
      if (v == null) return null;
      if (!v) { on = false; break; }
    }
    if (on) return f.value != null ? f.value : null;
  }
  return null;
}
// An optional operand nvdisasm leaves out under a head with tokens `toks`, and what its field holds then:
// null when it prints; else {by, value, why}, value null where the schema does not say. By value: left out
// exactly when it holds that value. By modifier: left out while the head lacks a token (IMAD's Ps prints
// only with .X). `self` (B2R's Pd): its own value decides under a head that prints it. `unsure`: another
// field decides.
function hiddenOf(o, toks) {
  const h = o && o.cond ? o.hidden : null;
  if (!h) return null;
  const said = fillOf(h, toks);
  const byValue = r => ({ by: 'value', value: r.value != null ? r.value : null, code: r.code,
    why: r.value != null ? `printed only when not ${r.value}` : `printed only when its field is not ${r.code}` });
  if (h.by === 'value') return byValue(h);
  if (h.by === 'modifier' && Array.isArray(h.when)) {
    let unsure = false;
    for (const cl of h.when) {
      const on = clauseOn(cl, toks);
      if (on === false) {
        const need = cl.print.length ? cl.print.map(t => '.' + t).join(' or ') : `.${cl.hide.join(' or .')}`;
        const off = !cl.print.length;
        return { by: 'modifier', value: said, need, off, why: `printed only ${off ? 'without' : 'with'} ${need}` };
      }
      if (on == null) unsure = true;
    }
    // Its own value may still leave it out, holding that value or the fill: known only where they agree.
    if (unsure) return { by: 'other', value: h.self && h.self.value !== said ? null : said, unsure: true, why: 'printed only when used' };
    return h.self ? byValue(h.self) : null;
  }
  return { by: 'other', value: h.self && h.self.value !== said ? null : said, unsure: true, why: 'printed only when used' };
}
// In a fixed order (registers, predicates, immediates, then by name), so a list does not reorder with the
// corpus. The editor's type choice offers these, never another.
const KIND_ORDER = ['R', 'UR', 'P', 'UP', 'I', 'FI'];
function slotKinds(doc, slot) {
  const by = new Map();
  for (const f of (doc && doc.forms) || []) {
    const o = f.operands.find(x => x.label === slot && !x.never);
    if (!o) continue;
    const k = by.get(o.kind) || { kind: o.kind, short: o.kind_short || o.kind, label: o.kind_label || o.kind, rows: 0, forms: 0 };
    k.rows += f.rows || 0;
    k.forms++;
    by.set(o.kind, k);
  }
  const rank = k => (KIND_ORDER.includes(k) ? KIND_ORDER.indexOf(k) : KIND_ORDER.length);
  return [...by.values()].sort((a, b) => rank(a.kind) - rank(b.kind) || (a.kind < b.kind ? -1 : a.kind > b.kind ? 1 : 0));
}
// R5 -> UR5: the text in o's kind when `n` (null: the zero register) fits its field (width, alignment, the
// URs silicon has), else null (undefined: no number to carry), and the new kind's own value stands.
function carryReg(n, o, count = 1, ur = null) {
  // a register another operand prints from the same window (`lockstep`) is never carried alone
  const f = n !== undefined && o && !o.lockstep && !(o.subs || []).some(s => s.lockstep) && ZERO_REG[o.kind]
    ? regField(o.kind, o.bits, count, ur, o) : null;
  if (!f) return null;
  if (n == null) return f.zero;
  if (!(n >= f.min && n <= f.max) || (f.count > 1 && (n % f.align || n > f.max + 1 - f.count))) return null;
  return o.kind + n;
}
// An edited slot takes the typed text and a left-out slot is added, so composeLine carries either like an
// operand the line wrote. `guard` null keeps the line's.
function layerEdits(host, edits, guard) {
  if ((!edits || !edits.size) && guard == null) return host;
  const written = host.written.slice();
  const slots = host.slots.map(s => {
    if (!edits || !edits.has(s.slot)) return s;
    // A type change that carried no value: the slot is the reader's to fill.
    if (edits.get(s.slot) === placeholderToken(s.slot)) { written[s.i] = null; return null; }
    written[s.i] = edits.get(s.slot);
    return Object.assign({}, s, { text: edits.get(s.slot) });
  }).filter(Boolean);
  for (const [slot, text] of edits || []) {
    if (host.slots.some(s => s.slot === slot) || text === placeholderToken(slot)) continue;
    slots.push({ i: written.length, slot, text });
    written.push(text);
  }
  return Object.assign({}, host, { guard: guard != null ? guard : host.guard, written, slots });
}
// slot -> text for each slot of `b` that `a` prints differently or not at all.
function slotsDiff(a, b) {
  const was = new Map(((a && a.slots) || []).map(s => [s.slot, s.text]));
  const out = new Map();
  for (const s of (b && b.slots) || []) if (was.get(s.slot) !== s.text) out.set(s.slot, s.text);
  return out;
}
// Each choosable modifier at its default (`dflt(md)`, null leaves it as typed) plus the values the text
// prints ([md, value]), so a chip turned back off takes the modifier out again.
function splitEdit(text, mods, dflt) {
  const got = omDetectAll(text, mods);
  const base = spellOperand(text, mods, md => (got[mods.indexOf(md)] == null ? null : dflt(md)));
  return { base, picks: mods.map((md, j) => [md, got[j]]).filter(([, v]) => v != null) };
}
function selectText(node) {
  try {
    const r = document.createRange();
    r.selectNodeContents(node);
    const s = window.getSelection();
    s.removeAllRanges();
    s.addRange(r);
  } catch (_) { /* nothing to select */ }
}
// The longest a reset waits for its page.
const WAIT_PAGE_MS = 15000;
// kindTrial: the most blocker sets tried together before naming the front of the list.
const TRIAL_SETS = 64;
function* subsetsOf(xs, n, from = 0, acc = []) {
  if (acc.length === n) { yield acc.slice(); return; }
  for (let i = from; i <= xs.length - (n - acc.length); i++) {
    acc.push(xs[i]);
    yield* subsetsOf(xs, n, i + 1, acc);
    acc.pop();
  }
}
const makeEl = el;

export { registerChoices, TRIAL_SETS, WAIT_PAGE_MS, carryReg, checkPart, editParts, fillOf, firstReg, floatFits, floatFormat,
  guardChoices, hexOf, hiddenOf, immField, layerEdits, leftOut, leftOutFields, leftOutParts, makeEl, operandIn, partnerAtTop, printsReg,
  regField, selectText, slotKinds, slotsDiff, spellParts, spellsExactly, splitEdit, subsetsOf, urSays };
