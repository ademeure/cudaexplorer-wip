"use strict";
// Copy as inline SASS: one atlas target, or nvdisasm's text of the Encoding lab's bits, as a KernelScope
// `__sass__` body line and block. Pure (no DOM, no fetch); symlinked into KernelScope's webui. KernelScope
// owns the grammar (inline_sass/syntax.py), whose tests judge this output; the refusal lists match it.
//
//   InlineCopy.format(doc, pick, opts) -> {ok: true, line, block, text, binders, notes} | {ok: false, refused, code}
//     doc   an atlas-op@1 document (tools/isa_atlas.py)
//     pick  {head, combo, form, hyp?, host?, shown?, edited?, guard?, regsBySlot?, rowRw?}: host is
//           {context, guard, operands: [{slot, text}]} someone wrote; shown/edited are {slot: text} from the
//           atlas sentence; rowRw is the row's own register reading (/api/atlas_rw for rowText), else the
//           form's widths are used.
//     opts  {regs: "binders"|"scratch"|"literal", style: "line"|"block", control?: [stall, Y, wr, rd, wait]}
//   An LDGSTS leads with LDGSTS_GUARD (studio/kernelscope/docs/INLINE_SASS.md §21). InlineCopy.rowText(doc,
//   pick) is the row text the widths are read from, or null where the copy refuses before any operand.
//
// An R register becomes a binder (up to 8 registers) or scratch; a uniform one is always scratch, desc[URn]
// is desc[AUTO]. Scratch follows vsass's groups (INLINE_SASS_GROUPS.md §3, §7), syntax v2: overlapping
// register tokens are one group of the smallest class holding them (V/UV 1, D/UD 2, Q/UQ 3-4, X/UX
// 5-8), each group its own index, a token naming the member it starts on (UIMAD.WIDE.U32.X UR6, UR7: UD0,
// UD0.y). A row groups across its operands; the atlas's own example groups per slot.
//
// Refusal codes: the grammar's own (control_flow, membar, barrier, syntax), and unfit_form (the form's
// print does not fit its slots), too_wide (past 256 bits / 8 registers), group_misaligned,
// unknown_operand_width (the row's own reading is a guess or for another line), no_target. Every width
// refusal offers "as written".
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  if (root) root.InlineCopy = api;
})(typeof window !== "undefined" ? window : null, function () {
  // syntax.py CONTROL_FLOW_OPCODES / BRANCH_OPCODES / EXIT_OPCODES / BLOCK_CONTROL_OPCODES / SYNC_BARRIER_OPCODES
  const CONTROL_FLOW_OPCODES = ["BRA", "BRX", "JMP", "JMX", "CAL", "CALL", "RET", "EXIT", "BSSY",
    "BSYNC", "BREAK", "BPT", "KILL", "JCAL", "RTT", "PRET", "PBK", "PCNT", "BRK", "CONT",
    "PLONGJMP", "LONGJMP", "SSY", "SYNC"];
  const BRANCH_OPCODES = ["BRA", "BRA.U", "BRA.U.ANY", "BRA.DIV"];
  const EXIT_OPCODES = ["EXIT"];
  const BLOCK_CONTROL_OPCODES = BRANCH_OPCODES.concat(EXIT_OPCODES);
  const SYNC_BARRIER_OPCODES = ["BAR.SYNC", "BAR.SYNC.DEFER_BLOCKING"];
  const CF = new Set(CONTROL_FLOW_OPCODES);
  // syntax.py CONTROL_FLOW_ALLOWED, word for word (D21)
  const CONTROL_FLOW_ALLOWED = "Allowed: EXIT, and BRA, BRA.U, BRA.U.ANY or BRA.DIV to a label of the " +
    "same block (a label on the last row is the block's end); each may carry " +
    "a guard and, as nvcc writes them, one predicate operand (@!P0 EXIT P1, " +
    "BRA.U !UP0, loop) or BRA.DIV's uniform mask register (BRA.DIV UR4, " +
    "loop). RET, calls, indirect jumps, BRA.INC/BRA.DEC/BRA.CONV, EXIT " +
    "modifiers and convergence barriers (BSSY/BSYNC) stay in CUDA (D21)";
  // The refusals the user reads leave out the design id.
  const ALLOWED_SHOWN = CONTROL_FLOW_ALLOWED.replace(/ \(D21\)$/, ".");
  // syntax.py _CONTROL_FLOW_WHY / _WHY_KEY
  const CF_WHY = {
    RET: "a block has no call frame to return from: CUDA's return in an inlined device function is a " +
      "branch nvcc owns, and a function with a real CALL/RET is refused at match time",
    CALL: "a call needs the calling convention and a callee, and a function that calls is refused at match time",
    BRX: "an indirect jump has no target the block CFG can resolve",
    JMP: "an indirect or absolute jump has no label the block CFG can resolve",
    BSSY: "convergence barriers pair across rows the block cannot see (nvcc owns the warp's reconvergence)",
    KILL: "KILL discards the thread outside EXIT's bookkeeping (a graphics op)",
    BPT: "a breakpoint or trap stops the kernel",
    PRE_VOLTA: "a pre-Volta control transfer no arch here encodes",
    "BRA.INC": "nvcc never emits it, and every CFG walk reads it as a plain " +
      "BRA, so what it counts is invisible to the scheduler and the verifier",
    "BRA.CONV": "every CFG walk reads it as unconditional and never walks its fall-through",
    BRA: "the block CFG models no other BRA form",
    EXIT: "an EXIT modifier changes what exiting does, and no tool models it; write plain EXIT",
  };
  const CF_WHY_KEY = { CAL: "CALL", JCAL: "CALL", JMX: "BRX", BSYNC: "BSSY", BREAK: "BSSY", SSY: "BSSY",
    SYNC: "BSSY", PBK: "BSSY", PCNT: "BSSY", BRK: "BSSY", CONT: "BSSY", RTT: "PRE_VOLTA", PRET: "PRE_VOLTA",
    PLONGJMP: "PRE_VOLTA", LONGJMP: "PRE_VOLTA", "BRA.DEC": "BRA.INC" };
  function controlFlowRefusal(head) {
    const base = head.split(".")[0];
    let key = base;
    if (base === "BRA") {
      const m = head.split(".").slice(1).map(x => "BRA." + x).find(x => x in CF_WHY || x in CF_WHY_KEY);
      key = m || "BRA";
    }
    key = CF_WHY_KEY[key] || key;
    return `${head} changes control flow in a way a __sass__ block does not support: ` +
      `${CF_WHY[key] || "the block CFG does not model it"}. ${ALLOWED_SHOWN}`;
  }
  // syntax.py _PRED_OPERAND_RE / _DIV_MASK_RE: a real predicate (a constant PT belongs in the guard)
  const PRED_OPERAND = /^!?(?:P[0-6]|UP[0-6]|VP\d+|UVP\d+)$/;
  // syntax.py _EXIT_OPERAND_RE: no uniform predicate
  const EXIT_OPERAND = /^!?(?:P[0-6]|VP\d+)$/;
  const DIV_MASK = /^(?:UR\d+|URZ|UV\d+|(?:!\$?|\$)[A-Za-z_]\w*(?:\.[0-7])?)$/;
  // syntax.py _control_row; the label is the copy's own `skip`.
  function controlRowWhy(head, guard, ops) {
    if (EXIT_OPCODES.includes(head)) {
      if (guard && /^@!?U/.test(guard)) {
        return `${guard} ${head}: EXIT takes a non-uniform guard (@P0, @!P0, @VP0); nvcc never writes a ` +
          `uniform one and it does not assemble. ${ALLOWED_SHOWN}`;
      }
      if (ops.length > 1 || (ops.length && !EXIT_OPERAND.test(ops[0]))) {
        return `'${head} ${ops.join(", ")}': EXIT takes at most one predicate operand (P0-P6 or a VP ` +
          `scratch, maybe negated, like @!P0 EXIT P1; not a uniform one, and a constant PT belongs in the guard). ` +
          `${ALLOWED_SHOWN}`;
      }
      return null;
    }
    const cond = ops.slice(0, -1);
    if (head === "BRA.DIV") {
      if (cond.length !== 1 || !DIV_MASK.test(cond[0])) {
        return `'${head} ${ops.join(", ")}': BRA.DIV takes one uniform mask register before its label ` +
          `(URn, URZ, a UV scratch or a binder, like BRA.DIV UR4, loop; ~URZ is not supported). ${ALLOWED_SHOWN}`;
      }
    } else if (cond.length > 1 || (cond.length && !PRED_OPERAND.test(cond[0]))) {
      return `'${head} ${ops.join(", ")}': ${head} takes at most one predicate operand before its label ` +
        `(like BRA.U !UP0, loop; a constant PT belongs in the guard). ${ALLOWED_SHOWN}`;
    }
    return null;
  }
  const SENTINEL = /^!?(?:RZ|URZ|PT|UPT)$/;
  const W_SFX = { 2: "_64", 4: "_128", 8: "_2x128" };
  // syntax.py WIDTH_SUFFIX: 256 bits; the widest scratch group (X, UX)
  const BINDER_MAX = 8, SCRATCH_MAX = 8;
  // [name, register file, group size]; test_vsass_classes.py holds this copy to vsass.VREG_CLASSES.
  const Names = globalThis.VregNames || require("./vreg_names.js");
  const {VREG_CLASSES, TOKEN_START, REG_NAME, alt} = Names;
  // `.64` after D0 is the address's pair suffix, never member .6. A member suffix fits only its own class's
  // members (V0.x, D0.z and Q0.7 are vsass refusals, never read as a register).
  const memberSfx = size => size <= 1 ? "" :
    "(?:\\.(?:lo|hi|" + (size === 2 ? "[xy01]" : size === 4 ? "d[01xy]|[xyzw0-3]" : "d[0-3xyzw]|q[01]|[xyzw0-7]") + ")(?!\\w))?";
  // A named scratch register (V_ax) is read where a numbered one is, except after `#`, a backtick or `(`, where the word
  // is a plan define (#Dsize), a label or a symbol (vsass._NOT_BEFORE_NAME), and after `!`, where it stays a binder's
  // last use, as before names. A numbered one reads as before names.
  const NAME_AT = "(?<![#`(!])";
  const scratchRe = file => new RegExp(TOKEN_START + "(?:" + [2, 4, 8, 1].map(sz => {
    const names = VREG_CLASSES.filter(c => c[1] === file && c[2] === sz).map(c => c[0]);
    const aliases = Names.VREG_ALIASES;
    names.push(...Object.keys(aliases).filter(old => names.includes(aliases[old])));
    const tail = memberSfx(sz) + "(?!\\.(?:[xyzw]\\w*|\\d(?!\\w)))";
    return names.length ? "(?:" + alt(names) + ")\\d+\\b" + tail
      + "|" + NAME_AT + "(?:" + alt(names) + ")" + REG_NAME + tail : null;
  }).filter(Boolean).join("|") + ")", "g");
  const R_SCRATCH = scratchRe("R");
  const UR_SCRATCH = scratchRe("UR");
  const UVP_SCRATCH = new RegExp("\\bUVP\\d+\\b|" + TOKEN_START + NAME_AT + "UVP" + REG_NAME, "g");
  const VP_SCRATCH = new RegExp("\\bVP\\d+\\b|" + TOKEN_START + NAME_AT + "VP" + REG_NAME, "g");
  // vsass.user_name; test_vsass_classes.py holds the letters to vsass.MEMBER_LETTERS.
  const MEMBER_LETTERS = "xyzw";
  const memberName = off => (off < MEMBER_LETTERS.length ? MEMBER_LETTERS[off] : String(off));
  const PARITY = new Set(["E", "O"]);
  const UNITS_WORD = { 3: "three", 5: "five", 6: "six", 7: "seven" };
  const REG_AT = /^(UR|UP|R|P)(\d+|Z|T)\b/;
  const REG_ONLY = /^(UR|UP|R|P)(\d+|Z|T)$/;
  const REG_ALL = /\b(UR|UP|R|P)(\d+|Z|T)\b/g;
  // tools/isa_atlas.py _KIND_TEMPLATES
  const KIND_TEMPLATES = {
    "RI": "[R{r}+0x10]", "RURI": "[R{r}+UR{u}+0x10]", "URI": "[UR{u}+0x10]",
    "RUR": "[R{r}+UR{u}]", "[RUR]": "[R{r}+UR{u}]",
    "desc[UR][RI]": "desc[UR{u}][R{r}.64+0x10]", "desc[UR][R]": "desc[UR{u}][R{r}.64]",
    "desc[UR]": "desc[UR{u}]", "gdesc[UR]": "gdesc[UR{u}]", "idesc[UR]": "idesc[UR{u}]",
    "tmem[UR]": "tmem[UR{u}]", "tmem[URI]": "tmem[UR{u}+0x10]",
    "c[I][I]": "c[0x0][0x10]", "c[I][RI]": "c[0x0][R{r}+0x10]",
    "c[I][URI]": "c[0x0][UR{u}+0x10]", "cx[UR][I]": "cx[UR{u}][0x10]",
    "cx[UR][RI]": "cx[UR{u}][R{r}+0x10]",
    "a[I]": "a[0x10]", "a[RI]": "a[R{r}+0x10]", "a[URI]": "a[UR{u}+0x10]", "a[R]": "a[R{r}]",
    "I": "0x1", "FI": "1",
  };
  // KernelScope's inline references ($x, !x, !$x, with a unit) and scratch registers
  const REF = /(?<![\w$!.])([$!])(?:(?<=!)\$)?([A-Za-z_]\w*)(?:\.([0-7]|[xyzw]|lo|hi|d[0-3xyzw]|q[01])(?!\w))?/g;
  const NEG_OK = /^(?:U?P[0-6T]|U?VP\d+|U?R\d+|U?RZ)$/i;
  const GUARD = /^@!?(?:U?P[0-6T]|U?VP\d+)$/;
  // An inline line's guard may also be a named scratch predicate (@VP_past_n, @!VP_done); a guard holds no binder.
  const INLINE_GUARD = new RegExp("^@!?(?:U?P[0-6T]|U?VP\\d+|U?VP" + REG_NAME + ")$");

  // At top-level commas (brackets and braces nest); empty ones drop.
  function splitTop(text) {
    const out = [];
    let depth = 0, cur = "";
    for (const ch of String(text || "")) {
      if ("[({".includes(ch)) depth++;
      else if ("])}".includes(ch)) depth = Math.max(0, depth - 1);
      if (ch === "," && depth === 0) { out.push(cur.trim()); cur = ""; } else cur += ch;
    }
    out.push(cur.trim());
    return out.filter(Boolean);
  }
  // tools/isa_atlas.py _split_head
  function splitHead(text) {
    let t = String(text || "").trim().replace(/;\s*$/, "").trim();
    let guard = "";
    const m = /^(@!?U?P(?:\d+|T))\s+/.exec(t);
    if (m) { guard = m[1]; t = t.slice(m[0].length); }
    const i = t.search(/\s/);
    return { guard, head: i < 0 ? t : t.slice(0, i), rest: i < 0 ? "" : t.slice(i).trim() };
  }
  // A control span at either end, an editor origin, a guard, the head and the operands; comments and ';' drop.
  function lexLine(text) {
    let t = String(text || "").replace(/\/\*.*?\*\//g, " ");
    const c = t.indexOf("//");
    if (c >= 0) t = t.slice(0, c);
    t = t.trim().replace(/^\[(?:0x[0-9a-fA-F]+|NEW)\]\s*/, "");
    let span = null;
    const isSpan = g => /^\{\s*!?\s*(?:(?:!|[SsYyWwRrBb][-0-9,]*)\s*)+\}$/.test(g) && /[Ss]\d/.test(g);
    let m = /^\{[^{}]*\}/.exec(t);
    if (m && isSpan(m[0])) { span = m[0]; t = t.slice(m[0].length).trim(); }
    t = t.replace(/;\s*$/, "").trim();
    m = /\{[^{}]*\}\s*$/.exec(t);
    if (m && span == null && isSpan(m[0].trim())) { span = m[0].trim(); t = t.slice(0, m.index).trim(); }
    t = t.replace(/;\s*$/, "").trim();
    let guard = "";
    let parts = t.split(/\s+/);
    if (parts[0] && parts[0].startsWith("@")) { guard = parts[0]; t = t.slice(guard.length).trim(); parts = t.split(/\s+/); }
    const head = parts[0] || "";
    const rest = t.slice(head.length).trim();
    return { guard, head, span, operands: splitTop(rest) };
  }
  // An inline row may spell the reuse flag .r, right after a register, a binder or a part (V{0}.r, Vtmp-.r,
  // |R4|.r, $q.w.r). The same pattern as KernelScope's inline_sass/syntax.py long_reuse, whose \w takes the
  // letters and digits of every script, as a binder's name may hold them ($aé.r).
  function longReuse(text) {
    return String(text || "").replace(/(?<=[\p{L}\p{N}_\]|}\-])\.r(?![\p{L}\p{N}_])/gu, ".reuse");
  }
  // Binders and scratch, numbered or named (V0, V_ax), read as registers of their file, desc[AUTO] as a descriptor.
  function readInline(text) {
    let s = longReuse(text).replace(/desc\[AUTO\]/g, "desc[UR4]");
    s = s.replace(REF, (all, kind, name) => (kind === "!" && NEG_OK.test(name) ? all : "R8"));
    return s.replace(UVP_SCRATCH, "UP1").replace(VP_SCRATCH, "P1").replace(UR_SCRATCH, "UR8").replace(R_SCRATCH, "R8");
  }

  // 2 by shape, 1 loosely, 0 not at all (tools/isa_atlas.py _token_fits).
  function tokenFits(tok, kind) {
    let t = String(tok).trim().replace(/^[-!~|]+/, "");
    let reg = REG_AT.exec(t);
    if (kind === "P" || kind === "UP") {
      if (/^U?PR$/.test(t)) return t.startsWith("U") === (kind === "UP") ? 2 : 1;
      if (reg && (reg[1] === "P" || reg[1] === "UP") && REG_ONLY.test(t)) return reg[1] === kind ? 2 : 1;
      return 0;
    }
    if (kind === "R" || kind === "UR") {
      if (t.startsWith("[")) { t = t.slice(1); reg = REG_AT.exec(t); }
      if (reg && reg[1] === kind) return 2;
      return t.includes("[") && [...t.matchAll(REG_ALL)].some(x => x[1] === kind) ? 1 : 0;
    }
    if (kind === "I" || kind === "FI") return /^\[?[-+]?(0x[0-9a-fA-F]+|\d|INF|QNAN|NAN)/.test(t) ? 2 : 0;
    if (Object.prototype.hasOwnProperty.call(KIND_TEMPLATES, kind)) {
      const tpl = KIND_TEMPLATES[kind];
      if (!tpl.includes("[")) return 0;
      if (t.startsWith(tpl.split("[")[0] + "[")) return 2;
      if (t.includes("[")) return 1;
      const inner = new Set([...tpl.replace(/\{[ru]\}/g, "0").matchAll(REG_ALL)].map(x => x[1]));
      return reg && REG_ONLY.test(t) && inner.has(reg[1]) ? 1 : 0;
    }
    return 1;
  }
  // In order to the schema's (a print omits sentinel operands such as a PT carry-out); the earliest operand
  // wins a tie; null when nothing matches (tools/isa_atlas.py _align_sample).
  function alignSample(samp, kinds) {
    const n = samp.length, m = kinds.length;
    if (n > m) return null;
    if (n === m) return samp.every((t, i) => tokenFits(t, kinds[i])) ? samp.slice() : null;
    const NEG = -Infinity;
    const best = Array.from({ length: n + 1 }, () => new Array(m + 1).fill(NEG));
    best[n][m] = 0;
    for (let i = n; i >= 0; i--) {
      for (let j = m - 1; j >= 0; j--) {
        if (m - j < n - i) continue;
        const skip = best[i][j + 1];
        let take = NEG;
        if (i < n) {
          const f = tokenFits(samp[i], kinds[j]);
          if (f && best[i + 1][j + 1] > NEG) take = f + best[i + 1][j + 1];
        }
        best[i][j] = Math.max(take, skip);
      }
    }
    if (best[0][0] === NEG) return null;
    const out = [];
    let i = 0;
    for (let j = 0; j < m; j++) {
      const f = i < n ? tokenFits(samp[i], kinds[j]) : 0;
      if (f && best[i + 1][j + 1] > NEG && f + best[i + 1][j + 1] >= best[i][j + 1]) { out.push(samp[i]); i++; }
      else out.push(null);
    }
    return i === n ? out : null;
  }

  function formOf(doc, form) {
    const fs = (doc && doc.forms) || [];
    return fs.find(f => f.vk === form) || fs.find(f => f.id === form) || null;
  }
  function sampleOperands(f) {
    return splitTop(splitHead(f.sample || "").rest.replace(/\.reuse\b/g, ""));
  }
  // null per operand the print leaves out, or null when the sample does not fit the form.
  function samplePrinted(f) {
    const ops = f.operands.filter(o => !o.never);
    const samp = sampleOperands(f);
    return samp.length ? alignSample(samp, ops.map(o => o.kind)) : null;
  }
  // {guard, head, operands: [{slot, text}], unplaced: [text]}
  function hostFromLine(doc, form, text, context = "listing") {
    const f = formOf(doc, form);
    const lx = lexLine(text);
    if (!f) return null;
    const ops = f.operands.filter(o => !o.never);
    const read = lx.operands.map(o => (context === "inline" ? readInline(o) : o).replace(/\.reuse\b/g, ""));
    const al = alignSample(read, ops.map(o => o.kind));
    if (!al) return { context, guard: lx.guard, head: lx.head, operands: [], unplaced: lx.operands.slice() };
    const out = [];
    let i = 0;
    ops.forEach((o, j) => { if (al[j] != null) out.push({ slot: o.label, text: lx.operands[i++] }); });
    return { context, guard: lx.guard, head: lx.head, operands: out, unplaced: [] };
  }

  const refuse = (code, refused) => ({ ok: false, refused, code });
  // {code, refused} in the grammar's code and words, or null.
  function refusalOf(head) {
    const base = String(head || "").split(".")[0];
    if (CF.has(base) && !BLOCK_CONTROL_OPCODES.includes(head)) {
      return { code: "control_flow", refused: controlFlowRefusal(head) };
    }
    if (base === "MEMBAR") {
      return { code: "membar", refused:  `${head} is not allowed in a __sass__ block; use the block's fence option (__sass__(fence, ${/* not a wait: a code example or abbreviated explanation. */ "…"}))` };
    }
    if (base.startsWith("BAR") && !SYNC_BARRIER_OPCODES.includes(head)) {
      return { code: "barrier", refused: `${head}: a __sass__ block takes only unpredicated BAR.SYNC or BAR.SYNC.DEFER_BLOCKING with one constant barrier ID 0-15` };
    }
    return null;
  }
  function refusal(head) {
    const r = refusalOf(head);
    return r ? r.refused : null;
  }
  // Nobody can say which printed operand fills which slot, so any copy could lose or misplace one.
  function unfitForm(head, ops, samp) {
    const slots = ops.map(o => `${o.label} (${o.kind_label || o.kind})`).join(", ");
    if (samp.length > ops.length) {
      return refuse("unfit_form", `${head}: nvdisasm prints ${samp.length} operands for this form (${samp.join(", ")}) ` +
        `and the form has ${ops.length} slot${ops.length === 1 ? "" : "s"} (${slots}); which operand fills which slot is unknown, ` +
        "so a copy would lose one");
    }
    return refuse("unfit_form", `${head}: nvdisasm's print of this form (${samp.join(", ")}) does not fit its slots ` +
      `(${slots || "none"}); which operand fills which slot is unknown, so a copy would misplace one`);
  }
  // The width in words, never a narrower binder.
  function tooWide(head, o, units, uniform, room, hint) {
    const verb = o.dir === "w" ? "writes" : o.dir === "rw" ? "reads and writes" : "reads";
    return refuse("too_wide", `${head}: ${o.label} ${verb} ${units} ${uniform ? "uniform " : ""}registers ` +
      `(${units * 32} bits); ${room}${hint ? "; " + hint : ""}`);
  }

  // CtrlWait.control's array from a 128-bit word (a BigInt or 32 hex digits).
  function controlOf(ic) {
    let w;
    try { w = typeof ic === "bigint" ? ic : BigInt("0x" + String(ic).replace(/^0x/i, "")); } catch (_) { return null; }
    if (w < 0n || w >= (1n << 128n)) return null;
    return [Number((w >> 105n) & 15n), 1 - Number((w >> 109n) & 1n), Number((w >> 110n) & 7n),
      Number((w >> 113n) & 7n), Number((w >> 116n) & 63n), Number((w >> 122n) & 15n)];
  }
  // KernelScope's ctrlSpan (webui/sasstransfer.js), exactly: Y is a raw yield bit of 0.
  function ctrlSpan(c) {
    if (!c) throw new Error("Control words are unavailable for one or more instructions.");
    if (c[2] === 6 || c[3] === 6) throw new Error("Reserved scoreboard 6 cannot be represented by an explicit control span.");
    const bars = [];
    for (let b = 0; b < 6; b++) if (c[4] & (1 << b)) bars.push(b);
    return `{S${c[0]}${c[1] ? " Y" : ""} W${c[2] < 6 ? c[2] : "-"} R${c[3] < 6 ? c[3] : "-"} B${bars.length ? bars.join(",") : "-"}}`;
  }
  function spanFor(c, head) {
    if (!c) return { why: "no control word" };
    let span;
    try { span = ctrlSpan(c); } catch (e) { return { why: e.message.replace(/\.$/, "") }; }
    if (c[0] === 0 && String(head).split(".")[0] !== "NOP") return { why: "stall 0 is legal on NOP only" };
    if (!c[1] && (c[0] === 0 || c[0] >= 12)) return { why: "stalls 0 and 12-15 need Y" };
    return { span };
  }

  // KernelScope's LDGSTS guard (studio/kernelscope/docs/INLINE_SASS.md §21, inline_sass/ldgsts_guard.py): the
  // never-executed rows ptxas puts before the first LDGSTS of a run. A copy carries them; the build adds none.
  const LDGSTS_GUARD_ROW = "{S1 W- R- B-} @!PT LDS RZ, [RZ]";
  const LDGSTS_GUARD = ["// ptxas's LDGSTS guard: without these rows an earlier STS to the same address can land over the copy",
    LDGSTS_GUARD_ROW, LDGSTS_GUARD_ROW, LDGSTS_GUARD_ROW];

  function regCounts(regs) {
    const n = { R: 0, UR: 0 };
    for (const e of regs || []) if (e && e.kind in n) n[e.kind] += Math.max(e.w || 0, e.r || 0);
    return n;
  }
  // The registers a binder needs for this part: a .d or .q part is smaller than its binder, and a half is half of it.
  function unitsOf(sub, operand) {
    if (sub === "lo" || sub === "hi") return 2 * Math.max(1, operand);
    const part = /^([dq])([0-3xyzw])$/.exec(sub);
    if (part) {
      const size = part[1] === "d" ? 2 : 4;
      return Math.max(size * 2, ((/\d/.test(part[2]) ? +part[2] : "xyzw".indexOf(part[2])) + 1) * size);
    }
    return (/^[0-7]$/.test(sub) ? Number(sub) : "xyzw".indexOf(sub)) + 1;
  }
  // vsass.fitting_class: never a parity class; null past the widest.
  function classFor(file, w) {
    let best = null;
    for (const c of VREG_CLASSES) {
      if (c[1] === file && c[2] >= w && !PARITY.has(c[0]) && (!best || c[2] < best[2])) best = c;
    }
    return best ? best[0] : null;
  }
  // A token's modifier under the width rule (vsass_widths.judge_part): bare only at its class's own width, else
  // the part as wide as its operand.
  function partName(cls, off, w) {
    const span = alignOf(w), whole = VREG_CLASSES.find(c => c[0] === cls)[2];
    if (span >= whole) return "";
    if (span === 1) return "." + memberName(off);
    return "." + (span === 2 ? "d" : "q") + off / span;
  }
  // The next power of two.
  const alignOf = w => { let p = 1; while (p < w) p *= 2; return p; };
  const REG_TOK = /(?<![\w$])(UR|R)(\d+)\b/g;
  const HOLE = /<[A-Za-z][A-Za-z0-9_]*>/;
  const READ_TIERS = ["rule", "synth", "learned"];
  const AS_WRITTEN = "copy it as written to keep its registers";

  // Per printed slot {o, j, lab, tok, src, sent}, `sent` its text in rowText; {refusal} before any operand.
  function rowItems(doc, pick) {
    const head = String((pick && pick.head) || "");
    const f = formOf(doc, pick && pick.form);
    if (!head || !f) return { refusal: refuse("no_target", "no atlas target to copy") };
    const why = refusalOf(head);
    if (why) return { refusal: refuse(why.code, why.refused) };
    const ops = f.operands.filter(o => !o.never);
    const samp = sampleOperands(f);
    const printed = samp.length ? alignSample(samp, ops.map(o => o.kind)) : null;
    if (samp.length && !printed) return { refusal: unfitForm(head, ops, samp) };
    const host = pick.host || null;
    const ctx = host ? (host.context === "inline" ? "inline" : "listing") : "atlas";
    const written = new Map(((host && host.operands) || []).map(x => [x.slot, x.text]));
    const shown = pick.shown || {};
    const edited = pick.edited || {};
    const items = [];
    ops.forEach((o, j) => {
      const lab = o.label;
      let tok = written.get(lab);
      const src = tok != null ? ctx : "atlas";
      if (tok == null && edited[lab] != null) tok = edited[lab];
      if (tok == null) {
        if (o.cond || (printed && printed[j] == null)) return;
        const p = printed ? printed[j] : null;
        tok = p != null && SENTINEL.test(p.trim()) ? p : (shown[lab] != null ? shown[lab] : (p != null ? p : o.text || ""));
      }
      tok = (src === "inline" ? longReuse(tok) : String(tok)).trim().replace(/\.reuse\b/g, "");
      // A placeholder reads as the form's spelling; an inline operand's binders and scratch as registers.
      const sent = HOLE.test(tok) ? String(o.text || lab) : src === "inline" ? readInline(tok) : tok;
      items.push({ o, j, lab, tok, src, sent });
    });
    return { head, f, ctx, host, items, text: [head, items.map(x => x.sent).join(", ")].filter(Boolean).join(" ") };
  }
  function rowText(doc, pick) {
    const r = rowItems(doc, pick || {});
    return r.refusal ? null : r.text;
  }
  function rowRwWhy(rw, text, n) {
    if (!rw || rw.ok === false) return `the viewer could not read this row's register widths (${(rw && (rw.error || rw.code)) || "no answer"})`;
    if (rw.text !== text) return `the register reading at hand is for another line (${rw.text}), not this one`;
    if (!READ_TIERS.includes(rw.tier) || rw.guessed || rw.unknown || rw.error) {
      return "its operand widths are unknown";
    }
    if (!Array.isArray(rw.ops) || rw.ops.length !== n) return "the register reading does not line up with the row's operands";
    return null;
  }
  const rangeText = (file, lo, hi) => (hi - lo > 1 ? `${file}${lo}-${file}${hi - 1}` : `${file}${lo}`);

  function format(doc, pick, opts = {}) {
    const mode = opts.regs === "scratch" || opts.regs === "literal" ? opts.regs : "binders";
    const rows = rowItems(doc, pick || {});
    if (rows.refusal) return rows.refusal;
    const { head, f, ctx, host, items } = rows;
    const rw = (pick.combo && f.rw_by_combo && f.rw_by_combo[pick.combo]) || f.rw || {};
    const rwops = rw.ops || [];
    // The row's own reading where the page passes one, else the form's.
    let own = null;
    if (mode !== "literal" && pick.rowRw) {
      const why = rowRwWhy(pick.rowRw, rows.text, items.length);
      if (why) return refuse("unknown_operand_width", `${head}: ${why}; ${AS_WRITTEN}`);
      own = pick.rowRw.ops;
    }
    const regsOf = (x, k) => (own ? own[k] || []
      : (pick.regsBySlot && pick.regsBySlot[x.lab]) || rwops[f.operands.indexOf(x.o)] || x.o.regs || []);
    // A 256-bit load's destinations are quads, whatever its mask enables (vsass_widths.operand_want).
    const maskedQuad = o => o.dir === "w" && head.split(".").includes("256") ? 4 : 0;
    const binders = new Map(), order = [], phys = new Map(), notes = [], noted = new Set();
    const count = Object.fromEntries(VREG_CLASSES.map(c => [c[0], 0]).concat([["VP", 0], ["UVP", 0]]));
    const note = name => {
      if (!noted.has(name)) { noted.add(name); notes.push(`${name} is scratch: give it a value before this line`); }
    };
    const scratch = (cls, reads) => {
      const name = cls + count[cls]++;
      if (reads) note(name);
      return name;
    };
    const binder = (key, want, role, n) => {
      let name = phys.get(key);
      if (name == null) {
        name = want;
        for (let k = 2; binders.has(name); k++) name = want + k;
        phys.set(key, name);
        order.push(name);
        binders.set(name, { roles: new Set(), n: 0 });
      }
      const b = binders.get(name);
      b.roles.add(role);
      b.n = Math.max(b.n, n);
      return name;
    };
    const base = head.split(".")[0];
    const local = base === "LDL" || base === "STL";
    // Pass 1: the k-th R or UR token takes the k-th entry of that file's reading, at least its `.64` suffix's.
    const per = [], spans = [];
    for (let k = 0; k < items.length; k++) {
      const x = items[k], tok = x.tok;
      per.push([]);
      if (x.src === "inline" || mode === "literal" || SENTINEL.test(tok) || x.o.kind === "P" || x.o.kind === "UP") continue;
      const q = { R: [], UR: [] };
      for (const e of regsOf(x, k)) if (e && e.kind in q) q[e.kind].push(e);
      const isAddr = tok.includes("[");
      const descEnd = tok.startsWith("desc[") ? tok.indexOf("]") : -1;
      for (const m of tok.matchAll(REG_TOK)) {
        const [m0, bank, num] = m, at = m.index;
        const e = q[bank].shift();
        if (own && e && e.tok != null && e.tok !== m0) {
          return refuse("unknown_operand_width", `${head}: the register reading does not line up with ${x.lab} ` +
            `(${m0} read as ${e.tok}); ${AS_WRITTEN}`);
        }
        const pair = tok.slice(at + m0.length, at + m0.length + 3) === ".64";
        const t = { m0, bank, num, w: Math.max(1, pair ? 2 : 0, maskedQuad(x.o), e ? Math.max(e.w || 0, e.r || 0) : 0) };
        per[k].push(t);
        if (bank === "UR" && at < descEnd) { t.auto = true; continue; }
        if (bank === "R" && isAddr && num === "1" && local) { t.keep = true; continue; }
        if (bank === "R" && mode !== "scratch") {
          if (t.w > BINDER_MAX) return tooWide(head, x.o, t.w, false, "a __sass__ binder holds at most 256 bits (8 registers)", AS_WRITTEN);
          continue;
        }
        if (t.w > SCRATCH_MAX) {
          return tooWide(head, x.o, t.w, bank === "UR", bank === "UR"
            ? "the widest uniform scratch group, UX, holds 256 bits (8 registers)"
            : "the widest scratch group, X, holds 256 bits (8 registers)", AS_WRITTEN);
        }
        // A row's registers are physical and shared across operands; the atlas's example groups per slot.
        t.span = { file: bank, ns: x.src === "listing" ? "" : x.lab, base: Number(num), w: t.w, lab: x.lab, m0 };
        spans.push(t.span);
      }
    }
    // Overlapping ranges of one file are one group of the smallest class holding their span.
    const byFile = new Map();
    for (const s of spans) {
      const key = s.file + "\u0000" + s.ns;
      if (!byFile.has(key)) byFile.set(key, []);
      byFile.get(key).push(s);
    }
    for (const list of byFile.values()) {
      let g = null;
      for (const s of list.slice().sort((a, b) => a.base - b.base)) {
        if (g && s.base < g.hi) { g.members.push(s); g.hi = Math.max(g.hi, s.base + s.w); } else g = { file: s.file, lo: s.base, hi: s.base + s.w, members: [s] };
        s.group = g;
      }
    }
    const checked = new Set();
    for (const s of spans) {
      const g = s.group;
      if (checked.has(g)) continue;
      checked.add(g);
      const size = g.hi - g.lo, uni = g.file === "UR";
      const labs = [...new Set(g.members.map(m => m.lab))];
      if (size > SCRATCH_MAX) {
        return refuse("too_wide", `${head}: ${labs.join(" and ")} share ${uni ? "uniform " : ""}registers ` +
          `${rangeText(g.file, g.lo, g.hi)}, ${size} registers (${size * 32} bits) in one group; ` +
          `the widest ${uni ? "uniform scratch group, UX" : "scratch group, X"}, holds 256 bits (8 registers); ${AS_WRITTEN}`);
      }
      g.cls = classFor(g.file, size);
      for (const m of g.members) {
        const off = m.base - g.lo;
        if (off % alignOf(m.w)) {
          const others = g.members.filter(o => o !== m).map(o => `${o.lab} (${rangeText(g.file, o.base, o.base + o.w)})`);
          return refuse("group_misaligned", `${head}: ${m.lab} (${rangeText(g.file, m.base, m.base + m.w)}, ${m.w} ` +
            `register${m.w === 1 ? "" : "s"}) shares registers with ${[...new Set(others)].join(", ")}; in one ${g.cls} group ` +
            `it would start at member .${memberName(off)}, and a ${m.w}-register operand must start on a member aligned to ` +
            `${alignOf(m.w)}; ${AS_WRITTEN}`);
        }
      }
    }
    // Pass 2: the copy's operands, in print order.
    const out = [];
    let unknown = false;
    items.forEach((x, k) => {
      const o = x.o, lab = x.lab, tok = x.tok, src = x.src;
      if (tok.includes("???")) unknown = true;
      const role = o.dir === "w" ? "out" : o.dir === "rw" ? "inout" : "in";
      if (src === "inline") {
        // The writer's own text stays; its binders are declared from their slot.
        const n = regCounts(regsOf(x, k));
        for (const m of tok.matchAll(REF)) {
          if (m[1] === "!" && NEG_OK.test(m[2])) continue;
          const pair = tok.slice(m.index + m[0].length, m.index + m[0].length + 3) === ".64";
          const inAddr = tok.includes("[");
          const operand = pair ? 2 : inAddr ? 1 : Math.max(1, n.R, maskedQuad(o));
          const units = m[3] == null ? operand : unitsOf(m[3], operand);
          if (units > BINDER_MAX) {
            x.wide = tooWide(head, o, units, false, "a __sass__ binder holds at most 256 bits (8 registers)");
            return;
          }
          binder("$" + m[2], m[2], inAddr ? "in" : role, units);
        }
        out.push(tok);
        return;
      }
      if (mode === "literal" || SENTINEL.test(tok)) { out.push(tok); return; }
      const reads = o.dir !== "w";
      if (o.kind === "P" || o.kind === "UP") {
        out.push(tok.replace(/(?<![\w$])(UP|P)([0-6])\b/g, (m0, kk) => {
          const key = src === "listing" ? m0 : lab + ":" + m0;
          if (!phys.has(key)) phys.set(key, scratch(kk === "UP" ? "UVP" : "VP", reads));
          return phys.get(key);
        }));
        return;
      }
      const isAddr = tok.includes("[");
      const toks = per[k];
      let i = 0;
      const t2 = tok.replace(REG_TOK, (m0, bank) => {
        const t = toks[i++];
        if (t.auto) return "\u0000AUTO";
        if (t.keep) return "R1";
        if (!t.span) {
          const key = src === "listing" ? m0 : lab + ":" + m0;
          // The part waits for the binder's final width, which a later operand on this register may widen.
          return "$" + binder(key, /^[A-Za-z]/.test(lab) ? lab.toLowerCase() : "x", isAddr ? "in" : role, t.w) + "\u0002" + t.w + "\u0002";
        }
        const g = t.span.group;
        // Scratch v2: each group its own index, a token the member it starts on.
        if (g.at == null) g.at = count[g.cls]++;
        const off = t.span.base - g.lo;
        const name = g.cls + g.at + partName(g.cls, off, t.span.w);
        if (bank === "UR" ? reads || isAddr : reads && !isAddr) note(name);
        return name;
      });
      out.push(t2.replace(/\u0000AUTO/g, "AUTO"));
    });
    // A row may name one register at two widths (IMAD.WIDE.U32 R6, R6, ...): the narrower is the binder's low part,
    // a 32-bit one by its letter while the binder has up to four (vsass.part_names).
    out.forEach((tok, k) => {
      out[k] = tok.replace(/\$(\w+)\u0002(\d+)\u0002/g, (m0, name, w) => {
        const span = alignOf(Number(w)), n = alignOf(binders.get(name).n);
        return "$" + name + (span >= n ? "" : span === 1 ? (n <= 4 ? ".x" : ".0") : span === 2 ? ".d0" : ".q0");
      });
    });
    const wide = items.map(x => x.wide).find(Boolean);
    if (wide) return wide;
    // A listing's P0 becomes scratch VP0, as does a guard typed into the atlas ($-bound is refused); an
    // inline line's own guard stays.
    let guard = host && host.guard ? String(host.guard) : !host && pick.guard ? String(pick.guard) : "";
    if (guard && ctx !== "inline" && mode !== "literal") {
      guard = guard.replace(/(?<![\w$])(UP|P)([0-6])\b/g, m0 => {
        if (!phys.has(m0)) phys.set(m0, scratch(m0.startsWith("UP") ? "UVP" : "VP", true));
        return phys.get(m0);
      });
    }
    if (guard && !(ctx === "inline" ? INLINE_GUARD : GUARD).test(guard)) {
      return refuse("syntax", `${guard} is not a predicate guard (want @P0, @!P0, @UP0, @!UP0, @VP0); binding a predicate with '$' is not supported`);
    }
    if (base === "BAR" && (guard || out.length !== 1 || !/^(?:0[xX][0-9a-fA-F]+|[0-9]+)$/.test(out[0])
        || parseInt(out[0], /^0[xX]/.test(out[0]) ? 16 : 10) >= 16)) {
      return refuse("barrier", `${[guard, head, out.join(", ")].filter(Boolean).join(" ")}: a __sass__ block takes only unpredicated BAR.SYNC or BAR.SYNC.DEFER_BLOCKING with one constant barrier ID 0-15`);
    }
    const branch = BRANCH_OPCODES.includes(head);
    if (BLOCK_CONTROL_OPCODES.includes(head)) {
      const why = controlRowWhy(head, guard, branch ? out.slice(0, -1).concat(["skip"]) : out);
      if (why) return refuse("control_flow", why);
    }
    // A branch's target becomes the label.
    const operands = branch ? out.slice(0, -1).concat(["skip"]) : out;
    if (branch) notes.push("BRA targets a label of the same block: skip: is a placeholder");
    if (unknown) notes.push("??? is a value nvdisasm cannot name: replace it before you build");
    // atlas.js composeLine's placeholder for a slot the reader fills.
    const holes = [...new Set(out.join(", ").match(/<[A-Za-z][A-Za-z0-9_]*>/g) || [])];
    if (holes.length) notes.push(`${holes.join(", ")} ${holes.length === 1 ? "is a placeholder" : "are placeholders"}: fill ${holes.length === 1 ? "it" : "them"} in before you build`);
    let span = "";
    if (opts.control) {
      const s = spanFor(opts.control, head);
      if (s.span) span = s.span + " ";
      else notes.push(`control span left out: ${s.why}`);
    }
    const row = span + [guard, head, operands.join(", ")].filter(Boolean).join(" ");
    // As the build would add them.
    const lead = base === "LDGSTS" ? LDGSTS_GUARD : [];
    const line = lead.concat([row]).join("\n");
    const decl = order.map(name => {
      const b = binders.get(name);
      const r = b.roles.has("inout") || (b.roles.has("in") && b.roles.has("out")) ? "inout" : b.roles.has("out") ? "out" : "in";
      // No suffix states 96, 160, 192 or 224 bits: the variable's own size decides.
      if (UNITS_WORD[b.n]) {
        notes.push(`${name} spans ${b.n * 32} bits: bind a ${b.n < 4 ? 128 : 256}-bit variable and use its first ${UNITS_WORD[b.n]} units`);
      }
      return `${r}${W_SFX[b.n] || ""}(${name})`;
    });
    const body = lead.concat([row]).map(t => "    " + t).concat(branch ? ["skip:", "    NOP"] : []);
    const block = `__sass__(${decl.join(", ")}) {\n${body.join("\n")}\n}`;
    if (pick.hyp) notes.push("this head may not assemble: check it before you build");
    return { ok: true, line, block, text: opts.style === "block" ? block : line, binders: decl, notes };
  }

  // The resolver assigns slots; this only locates those exact tokens in its input.
  // Unknown layouts refuse rather than rebuilding the instruction's punctuation.
  function editReading(text, r) {
    if (!r?.target || typeof text !== "string") return null;
    const m = /^(?:(@!?\S+)\s+)?([A-Za-z_][\w.]*)/.exec(text);
    if (!m || (m[1] || "") !== (r.written?.guard || "") || m[2] !== r.target.head) return null;
    const slots = r.target.slots || [], written = r.written?.operands || [];
    if (slots.length !== written.length) return null;
    const spans = { head: {start:m[0].length-m[2].length, end:m[0].length},
      guard: {start:0, end:(m[1] || "").length} };
    let pos = m[0].length;
    const operands = [];
    for (let i = 0; i < written.length; i++) {
      const s = slots.find(s => s.i === i), token = written[i];
      if (!s || s.text !== token || operands.some(x => x.slot === s.slot)) return null;
      const sep = (i ? /^\s*,\s*/ : /^\s+/).exec(text.slice(pos));
      if (!sep) return null;
      pos += sep[0].length;
      if (text.slice(pos, pos + token.length) !== token) return null;
      spans['operand:' + s.slot] = {start:pos, end:pos+token.length};
      operands.push({slot:s.slot, text:token}); pos += token.length;
    }
    if (text.slice(pos).trim()) return null;
    return { value: {op:r.target.op, head:r.target.head, form:r.target.form,
      guard:r.written?.guard || "", operands}, spans };
  }
  function editDelta(text, r, desired, intent, axes) {
    const read = editReading(text, r);
    if (!read || !desired || !intent) return null;
    const changes = [], add = (field, old, value, span) => {
      if (typeof value !== 'string' || !span) return false;
      if (old !== value) changes.push({field, old, value, ...span});
      return true;
    };
    const before = read.value;
    if (intent.head || intent.all) {
      // Name the mnemonic and every changed modifier token separately.
      if (typeof intent.head !== 'string') return null;
      const old = before.head.split('.'), next = intent.head.split('.');
      const at = read.spans.head.start;
      let offset = 0;
      for (let i = 0; i < Math.max(old.length, next.length); i++) {
        const a = old[i] == null ? '' : (i ? '.' : '') + old[i];
        const b = next[i] == null ? '' : (i ? '.' : '') + next[i];
        add(i ? 'modifier:' + i : 'mnemonic', a, b, {start:at+offset,end:at+offset+a.length});
        offset += a.length;
      }
    } else {
      for (const j of intent.axes || []) {
        const a = axes?.before?.[j], b = intent.axisValues?.[j];
        if (a == null || b == null) return null;
        const old = a ? '.' + a : '', value = b ? '.' + b : '';
        const prefix = axes.before.slice(0,j).filter(Boolean).map(x => '.'+x).join('');
        const start = read.spans.head.start + before.op.length + prefix.length;
        if (text.slice(start,start+old.length) !== old) return null;
        add('modifier:' + j, old, value, {start,end:start+old.length});
      }
    }
    if ((intent.guard || intent.all) && !add('guard', before.guard, intent.guardValue, read.spans.guard)) return null;
    const slots = intent.all ? before.operands.map(x=>x.slot) : intent.slots || [];
    for (const slot of slots) {
      const a = before.operands.find(x=>x.slot===slot);
      if (!a || !add('operand:'+slot,a.text,intent.values?.[slot],read.spans['operand:'+slot])) return null;
    }
    const form = intent.form || intent.all ? intent.formValue : before.form;
    if (typeof form !== 'string') return null;
    return { base:before, changes, form };
  }
  function spliceDelta(text, r, delta) {
    const read = editReading(text,r);
    if (!read || !delta || JSON.stringify(read.value) !== JSON.stringify(delta.base)
        || !Array.isArray(delta.changes) || delta.changes.length > 64) return null;
    const patches = [], fields = new Set();
    for (const c of delta.changes) {
      if (!c || typeof c.field !== 'string' || fields.has(c.field) || typeof c.old !== 'string' || typeof c.value !== 'string'
          || /[\r\n;]/.test(c.value) || (c.field.startsWith('operand:') && splitTop(c.value).length !== 1)
          || !Number.isInteger(c.start) || !Number.isInteger(c.end)
          || c.start < 0 || c.end < c.start || text.slice(c.start,c.end) !== c.old) return null;
      fields.add(c.field);
      const span = read.spans[c.field], head = read.spans.head;
      if (span ? span.start !== c.start || span.end !== c.end
          : !/^(mnemonic|modifier:\d+)$/.test(c.field) || c.start < head.start || c.end > head.end
            || (c.field === 'mnemonic' ? !/^\w+$/.test(c.value) : !/^(?:\.[\w.]+)?$/.test(c.value))) return null;
      const value = c.field === 'guard' && !c.old && c.value ? c.value + ' ' : c.value;
      patches.push({...c,value, end:c.field === 'guard' && c.old && !c.value ? read.spans.head.start : c.end});
    }
    patches.sort((a,b)=>a.start-b.start);
    if (patches.some((p,i)=>i && p.start<patches[i-1].end)) return null;
    let line = text;
    for (const p of patches.slice().reverse()) line = line.slice(0,p.start)+p.value+line.slice(p.end);
    const parsed = lexLine(line), old = read.value;
    if (parsed.operands.length !== old.operands.length) return null;
    const expected = {op:parsed.head.split('.')[0],head:parsed.head,form:delta.form,guard:parsed.guard,
      operands:old.operands.map((x,i)=>({slot:x.slot,text:parsed.operands[i]}))};
    return {line, expected};
  }
  function deltaMatches(text, r, expected) {
    const read = editReading(text.trim(),r);
    return !!read && JSON.stringify(read.value) === JSON.stringify(expected);
  }

  return { format, rowText, refusal, hostFromLine, lexLine, splitTop, splitHead, readInline, longReuse, tokenFits,
    editReading, editDelta, spliceDelta, deltaMatches,
    alignSample, samplePrinted, controlOf, ctrlSpan, spanFor, LDGSTS_GUARD,
    CONTROL_FLOW_OPCODES, BRANCH_OPCODES, EXIT_OPCODES, BLOCK_CONTROL_OPCODES, CONTROL_FLOW_ALLOWED,
    SYNC_BARRIER_OPCODES, KIND_TEMPLATES };
});
