"use strict";
// Browser copy of the inline SASS width rule and its sentences: kerneltools.vsass_widths (judge_part,
// width_message, taken_note, other_scratch) and kerneltools.vsass (part_names, no_part_message), so the ISA
// Atlas's operand editor refuses a binder or scratch register with the words a build uses. The Python is the
// owner, and studio/kernelscope/tests/test_width_words_parity.py runs both over every case and fails on any
// difference. A binder's registers are an aligned group by construction, so its offset decides alignment here,
// as it does for a scratch register.
(function (root) {
  const Names = root.VregNames || (typeof require === "function" ? require("./vreg_names.js") : null);
  const LETTERS = "xyzw";
  const PARITY = new Set(["E", "O"]);
  const DOUBLE_TWIN = { FADD: "DADD", FMUL: "DMUL", FFMA: "DFMA", FSETP: "DSETP", FSET: "DSET", FMNMX: "DMNMX" };
  const FLOAT_TWIN = Object.fromEntries(Object.entries(DOUBLE_TWIN).map(([f, d]) => [d, f]));
  const GLOBAL_ADDRESS_ROOTS = new Set(["LD", "LDG", "ST", "STG", "ATOM", "ATOMG", "RED", "LDGSTS"]);
  // 1 << (w - 1).bit_length(): the group that holds w registers
  const group = w => { let p = 1; while (p < w) p *= 2; return p; };
  const upTo = n => Array.from({ length: n }, (_, k) => k);
  const classSize = cls => { const c = Names.VREG_CLASSES.find(x => x[0] === cls); return c ? c[2] : 0; };

  function normalPart(sub) {
    if (sub == null || sub === "") return null;
    if (/^\d+$/.test(sub)) return Number(sub);
    if (LETTERS.includes(sub) && sub.length === 1) return LETTERS.indexOf(sub);
    if (sub[0] === "d" && sub.length === 2 && LETTERS.includes(sub[1])) return "d" + LETTERS.indexOf(sub[1]);
    return sub;
  }
  function partSpan(n, part) {
    if (part == null) return [0, n];
    if (typeof part === "number") return part < n ? [part, 1] : null;
    if (part === "lo" || part === "hi") return n < 2 || n % 2 ? null : [part === "lo" ? 0 : n / 2, n / 2];
    const size = part[0] === "d" ? 2 : 4, first = Number(part[1]) * size;
    return n > size && first + size <= n ? [first, size] : null;
  }
  function partName(base, n, size, k) {
    if (size === 1) return n <= 4 ? `${base}.${LETTERS[k]}` : `${base}.${k}`;
    return `${base}.${size === 2 ? "d" : "q"}${k}`;
  }
  function partNames(base, n, size, ks, choice = true) {
    const lettered = size === 1 && n <= 4, name = k => partName(base, n, size, k);
    if (ks.length === 1) return lettered ? `${name(ks[0])} or ${base}.${ks[0]}` : name(ks[0]);
    if (ks.length === 2 && n === 2 * size) {
      if (!choice) return `${name(0)} and ${name(1)}` + (lettered ? ", also written .0 and .1" : "");
      if (lettered) return `${name(0)} or ${base}.0 (low half), or ${name(1)} or ${base}.1 (high half)`;
      return `${name(0)} (low half) or ${name(1)} (high half)`;
    }
    const a = ks[0], b = ks[ks.length - 1], span = `${name(a)} to ${name(b)}`;
    if (!lettered) return choice ? `one of ${span}` : span;
    return choice ? `one of ${span} (.${a} to .${b})` : `${span}, also written .${a} to .${b}`;
  }
  function noPartMessage(shown, base, n, part) {
    const bits = n * 32;
    if (typeof part === "number") {
      if (n === 1) return `${shown}: ${base} is only 32 bits: write ${base}.`;
      return `${shown}: ${base} is only ${bits} bits, so its 32-bit parts are ${partNames(base, n, 1, upTo(n), false)}.`;
    }
    if (part === "lo" || part === "hi") return `${shown}: ${base} is only ${bits} bits, so it has no halves: write ${base}.`;
    const size = part[0] === "d" ? 2 : 4;
    if (n <= size) return `${shown}: ${base} is only ${bits} bits: write ${base}.`;
    return `${shown}: ${base} is only ${bits} bits, so its ${size * 32}-bit parts are ` +
      `${partNames(base, n, size, upTo(n / size), false)}.`;
  }
  function whatToWrite(base, n, part, want) {
    if (want === n) return `write ${base}`;
    const size = group(want);
    if (size > 4 || n <= size) return null;
    if (typeof part === "number" && size > 1) return `write ${partNames(base, n, size, [Math.floor(part / size)])}`;
    return `write ${partNames(base, n, size, upTo(n / size))}`;
  }
  // vsass.fitting_class: the smallest class of the file that holds width, never a parity class
  function fittingClass(file, width) {
    let best = null;
    for (const c of Names.VREG_CLASSES) if (c[1] === file && c[2] >= width && !PARITY.has(c[0]) && (!best || c[2] < best[2])) best = c;
    return best ? best[0] : null;
  }
  function otherScratch(file, base, want, taken) {
    const cls = fittingClass(file, want);
    if (cls == null) return null;
    const m = /^([A-Z]+)(\d*)/.exec(base);
    const own = Names.VREG_ALIASES[m[1]] || m[1], same = `${cls}${m[2] || 0}`;
    let k = 0;
    while (taken.has(`${cls}${k}`)) k++;
    const note = classSize(cls) < classSize(own) ? `${same} is not part of ${base}` : `${base} is not part of ${same}`;
    return `use a ${classSize(cls) * 32}-bit scratch register such as ${cls}${k} (${note})`;
  }
  function widthMessage(c, span, want, blocked) {
    const bits = span[1] * 32, verb = c.access === "w" ? "writes" : "reads", fixes = [];
    if (c.inAddress && want === 1 && c.n === 2 && GLOBAL_ADDRESS_ROOTS.has(c.opcode.split(".")[0])) {
      fixes.push(`write ${c.base}.64`);
    } else {
      const fix = whatToWrite(c.base, c.n, c.part, want);
      if (fix != null) fixes.push(fix);
      else if (!c.scratch && want <= 8) fixes.push(`use a ${group(want) * 32}-bit variable`);
    }
    if (c.scratch && (!fixes.length || c.n > want)) {
      const other = otherScratch(c.scratch, c.base, want, c.taken);
      if (other) fixes.push(other);
    }
    if (!fixes.length) fixes.push(`use raw registers, since no binder or scratch register holds ${want * 32} bits`);
    const op = c.opcode.split(".")[0];
    const twin = bits === 64 ? DOUBLE_TWIN[op] : bits === 32 ? FLOAT_TWIN[op] : undefined;
    if (twin && c.roots.has(twin) && !(c.scratch && c.n > want)) fixes.push(`use ${twin}`);
    return `${c.shown} is ${bits} bits but ${c.opcode} ${verb} ${want * 32}${blocked}: ` + fixes.join(", or ") + ".";
  }
  function takenNote(c, span, want) {
    const verb = c.access === "w" ? "writes" : "reads", first = span[0] * 32;
    const took = span[0] === 0 && span[1] > want && c.shown === c.base ? `took its low ${want * 32} bits`
      : `took bits ${first} to ${first + want * 32 - 1} of ${c.base}`;
    return `${c.shown} is ${span[1] * 32} bits but ${c.opcode} ${verb} ${want * 32}: ${took}.`;
  }
  // vsass_widths.fits_exactly: an operand of 3, 5, 6 or 7 registers takes the group that holds it, bare
  const fitsExactly = (size, want) => size === want || (![1, 2, 4, 8].includes(want) && size === group(want));
  // vsass_widths.operand_want: a 256-bit load's destinations are quads, whatever its mask enables
  const operandWant = (opcode, want, access) => opcode.split(".").includes("256") && access === "w" ? 4 : want;

  // One reference against one operand: {why, note}. why is the refusal (null when it may stand); note is the
  // line force records when it lets a mismatch through. c: {shown, base, n, sub, opcode, want, access ("r" or
  // "w"), scratch (the register file of a scratch register, null for a binder), inAddress, roots (the arch's
  // mnemonics), forcing, taken (the scratch registers the row names)}.
  function judge(raw) {
    const c = Object.assign({ scratch: null, inAddress: false, forcing: false }, raw);
    c.roots = c.roots instanceof Set ? c.roots : new Set(c.roots || []);
    c.taken = c.taken instanceof Set ? c.taken : new Set(c.taken || []);
    c.part = normalPart(c.sub);
    // a one-register scratch class has no parts at all (vsass.member_index)
    if (c.scratch && c.n === 1 && c.sub != null) {
      const p = /^(?:[xyzw0-7]|d[0-3xyzw]|q[01]|lo|hi)$/.test(c.sub) ? c.part : 0;
      return { why: noPartMessage(c.shown, c.base, 1, p), note: null };
    }
    const span = partSpan(c.n, c.part);
    if (!span) return { why: noPartMessage(c.shown, c.base, c.n, c.part), note: null };
    const want = operandWant(c.opcode, c.want, c.access);
    if (fitsExactly(span[1], want)) return { why: null, note: null };
    const refusal = (blocked = "") => ({ why: widthMessage(c, span, want, blocked), note: null });
    if (span[0] + want > c.n) {
      return refusal(c.forcing ? `, and force cannot ${c.access === "w" ? "write" : "read"} past ${c.base}` : "");
    }
    // an operand of 3, 5, 6 or 7 registers starts where the group that holds it does
    if (span[0] % group(want)) {
      if (!c.forcing) return refusal();
      return refusal(want === 2 ? `, and ${c.opcode} faults on an odd register even with force`
        : `, and ${c.opcode} needs a register divisible by ${group(want)} even with force`);
    }
    return c.forcing ? { why: null, note: takenNote(c, span, want) } : refusal();
  }
  // The scratch registers a text names, each as its class's own name and number (vsass_widths.scratch_taken).
  // `!D0` is the last use of a binder named D0, never a scratch register.
  function scratchTaken(text) {
    const out = new Set();
    const re = new RegExp("(?<![\\w$.!])(" + Names.VREG_ALT + ")(\\d+)\\b", "g");
    for (const m of String(text || "").matchAll(re)) out.add((Names.VREG_ALIASES[m[1]] || m[1]) + m[2]);
    return out;
  }
  // vsass_widths.starts_address: the token at `at` in `text` opens a global address bracket as its base register.
  function startsAddress(text, at, len) {
    const before = text.slice(0, at).trimEnd();
    if (!before.endsWith("[") || text.startsWith(".U32", at + len) || /\bdesc\s*\[$/.test(before)) return false;
    return !before.includes("LDGSTS") || before.slice(0, -1).trimEnd().endsWith("]");
  }
  // A global address bracket whose register a `.64` makes a pair (the advice "write $p.64").
  const pairsWith64 = opcode => GLOBAL_ADDRESS_ROOTS.has(String(opcode).split(".")[0]);
  const api = { judge, noPartMessage, partNames, normalPart, partSpan, scratchTaken, startsAddress, pairsWith64 };
  root.WidthWords = api;
  if (typeof module === "object" && module.exports) module.exports = api;
})(globalThis);
