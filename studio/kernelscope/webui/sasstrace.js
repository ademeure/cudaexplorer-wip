"use strict";
// The SASS trace pane's widget: the records of a kernelscope/sasstrace@1 capture (docs/SASS_TRACE.md), one row per
// record and one column per shown lane, or the register state at a record. Like ktimeline.js it fetches nothing and
// knows no panes: the host owns the data (setData), downloads (onFetch) and joins (onHover, onPick, onSource, subexpr).
// info.pc, the record's original row address, is the join; info.row is another numbering and only a fallback. Values
// are 32-bit words shown per `format`: auto types each (typesOf) and shows integers in decimal or hex; lanes that agree
// show once; the tooltip carries hex, unsigned, signed and float. Nothing here launches a kernel.
(function () {
  const MAX_ROWS = 4096;
  const PAGE_LIMIT = 1024;
  const LANES = 32;
  const TOK = typeof module === "object" && module.exports
    ? require("./sass_tokens.js")
    : (typeof window !== "undefined" && window.KSassTokens) || null;
  const GUARD_PRED_RE = (TOK && TOK.GUARD_PRED_RE) || /^\s*@!?U?P\w+\s+/;
  const REG_ONLY_RE = (TOK && TOK.REG_ONLY_RE) || /^(U?R|U?P)\d+$/;
  const stripPredGuard = (s) => (TOK ? TOK.stripPredGuard(s) : String(s == null ? "" : s).replace(GUARD_PRED_RE, ""));
  const esc = (typeof escHtml === "function") ? (s) => escHtml(s == null ? "" : s)
    : (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  /** PURE: a count of four digits or more, grouped ("2,944", "265,542,279"). */
  const group = (n) => (/^\d{4,}$/.test(String(n)) ? String(n).replace(/\B(?=(\d{3})+(?!\d))/g, ",") : String(n));
  // "N word(s)" takes the form its count asks and its count is grouped ("2,944 records"), bare counts of five or
  // more digits are grouped (a bare four-digit number may be a year or an id), and the Timeline's
  // {"ctas":[a,b]} reads "CTAs a–b only". Everything else stays as the serve wrote it.
  function plainCounts(s) {
    let t = String(s == null ? "" : s);
    t = t.replace(/the request's warps filter \{"ctas":\[(\d+),\s*(\d+)\]\}/g, "CTAs $1\u2013$2 only");
    t = t.replace(/(\d[\d,]*)((?:\s+[A-Za-z-]+){0,2}?)\s+([A-Za-z]+)\(s\)/g,
      (m, n, mid, w, at, all) => (/[\w.#]/.test(all[at - 1] || "") ? n : group(n)) + mid + " " +
        (n.replace(/,/g, "") === "1" ? w : w + "s"));
    t = t.replace(/\b([A-Za-z]+)\(s\)/g, "$1s");
    // Never inside a name or a JSON value ("phase-10000", "max_warps":10000).
    return t.replace(/(^|[^\w.,:"'-])(\d{5,})(?![\w."'-]|,\d)/g, (m, pre, n) => pre + group(n));
  }

  // columns-v1 -> rows (the serve's ktime.wire.columnar).
  function decodeColumns(node, n) {
    if (!node || typeof node !== "object") return [];
    if (Object.prototype.hasOwnProperty.call(node, "constant")) return new Array(n).fill(node.constant);
    if (node.values) {
      if (n != null && node.values.length !== n) throw new Error("truncated record column");
      return node.values;
    }
    const object = Array.isArray(node.keys), rows = new Array(n);
    for (let i = 0; i < n; i++) rows[i] = object ? {} : [];
    for (let j = 0; j < node.columns.length; j++) {
      const values = decodeColumns(node.columns[j], n), key = object ? node.keys[j] : j;
      for (let i = 0; i < n; i++) {
        if (key === "__proto__") Object.defineProperty(rows[i], key, { value: values[i], enumerable: true, writable: true, configurable: true });
        else rows[i][key] = values[i];
      }
      for (const i of (node.missing && node.missing[j]) || []) delete rows[i][key];
    }
    return rows;
  }
  const ADDR_PAIR = new Set(["global", "generic"]);     // the spaces whose address is a register pair (slots.py)
  /** The records of a page, decoded; `n` is the page's `count`. */
  function rowsOf(page) {
    if (!page || !page.records) return [];
    const n = typeof page.count === "number" ? page.count
      : (page.records.values ? page.records.values.length : 0);
    if (!n) return [];
    const rows = decodeColumns(page.records, n);
    // A global or generic address is a 64-bit pair read as two words; its record carries each lane's whole address
    // (`addr`), so the high word's own record is folded into it (docs/SASS_TRACE.md §3b). A shared or local address
    // is one word, and `pair: false` marks a wide address whose first record is a 32-bit term added to a uniform
    // pair, so in both the next register is never folded.
    for (let i = 1; i < rows.length; i++) {
      const lo = rows[i - 1], hi = rows[i];
      if (lo.addr && ADDR_PAIR.has(lo.addr.space) && lo.addr.pair !== false && /^in/.test(String(hi.kind)) && hi.kind === lo.kind
          && hi.row === lo.row && hi.reg === lo.reg + 1)
        hi.addrHalf = true;
    }
    return rows;
  }
  // null = every lane; undefined = not a lane list, the same pieces the serve's parse_lanes refuses.
  function parseLanes(text) {
    const t = String(text == null ? "" : text).trim().toLowerCase();
    if (!t || t === "all" || t === "*") return null;
    const out = new Set();
    for (const part of t.split(",")) {
      const p = part.trim();
      if (!p) continue;
      const m = /^(\d+)\s*-\s*(\d+)$/.exec(p);
      if (m) {
        const a = +m[1], b = +m[2];
        if (a > b || b >= LANES) return undefined;   // the serve refuses 7-3 too
        for (let i = a; i <= b; i++) out.add(i);
      } else if (/^\d+$/.test(p) && +p < LANES) out.add(+p);
      else return undefined;               // not a lane list
    }
    return out.size ? [...out].sort((a, b) => a - b) : undefined;
  }
  const _dv = typeof DataView === "function" ? new DataView(new ArrayBuffer(4)) : null;
  function f32(word) {
    if (!_dv) return NaN;
    _dv.setUint32(0, word >>> 0, true);
    return _dv.getFloat32(0, true);
  }
  function half(bits) {              // IEEE binary16 -> number
    const s = (bits >> 15) & 1, e = (bits >> 10) & 0x1f, m = bits & 0x3ff;
    let v;
    if (e === 0) v = m * Math.pow(2, -24);
    else if (e === 31) v = m ? NaN : Infinity;
    else v = (1 + m / 1024) * Math.pow(2, e - 15);
    return s ? -v : v;
  }
  function bf16(bits) { return f32((bits & 0xffff) << 16); }
  // Trailing zeros go only after a decimal point: 100000 has none, and stripping its zeros would show "1".
  // A value just under 1e6 rounds up into exponent form in toPrecision, so it takes the exponent format.
  const trimZeros = (t) => (t.includes(".") ? t.replace(/\.?0+$/, "") : t);
  const fixedF = (v, t) => (t.includes("e") ? v.toExponential(4) : trimZeros(t));
  const fmtF = (v) => Number.isFinite(v) ? (Math.abs(v) >= 1e6 || (Math.abs(v) < 1e-4 && v !== 0) ? v.toExponential(4) : fixedF(v, v.toPrecision(6))) : String(v);
  /** One 32-bit word under a format. */
  function fmtValue(word, fmt) {
    const w = word >>> 0;
    switch (fmt) {
      case "u32": return String(w);
      case "i32": return String(w | 0);
      case "f32": return fmtF(f32(w));
      case "f16x2": return fmtF(half(w & 0xffff)) + " · " + fmtF(half(w >>> 16));
      case "bf16x2": return fmtF(bf16(w & 0xffff)) + " · " + fmtF(bf16(w >>> 16));
      default: return "0x" + w.toString(16).padStart(8, "0");
    }
  }
  function tipOf(word) {
    const w = word >>> 0;
    return `hex 0x${w.toString(16).padStart(8, "0")}  u32 ${w}  i32 ${w | 0}  f32 ${fmtF(f32(w))}`;
  }
  // Value types (docs/SASS_TRACE.md "Value types"): f32, f16x2, bf16x2, i32, u32, and the register pairs f64, i64, u64.
  const FTY = { F64: "f64", F32: "f32", TF32: "f32", F16: "f16x2", BF16: "bf16x2" };
  const WIDE = new Set(["f64", "i64", "u64"]);
  function opOf(sass) {
    const op = stripPredGuard(sass).trim().split(/\s+/)[0] || "";
    const parts = op.split(".");
    return { op, parts, root: parts[0] };
  }
  const intTy = (toks, wide) => (toks.some((p) => /^U(8|16|32|64)$/.test(p)) ? "u" : "i") + (wide ? "64" : "32");
  const lastOf = (parts, re) => parts.slice(1).filter((p) => re.test(p)).pop();
  /** PURE: the type a row's opcode writes, or "" for an op that moves bits without one (MOV, SEL, SHFL, PRMT, a plain
   *  load): a reader types those. A conversion writes its first type, an MMA its accumulator, U ops as their twins. */
  function opType(sass) {
    const { op, parts, root } = opOf(sass);
    // HFMA2 Rd, -RZ, RZ, imm, imm is the compiler's move of a 32-bit constant, not half arithmetic
    if (/^HFMA2$/.test(root) && /^\S+\s+[^,]+,\s*-?RZ\s*,\s*-?RZ\s*,/.test(stripPredGuard(sass).trim()))
      return "";
    if (/MMA$/.test(root)) {
      const ty = parts.slice(1).find((p) => /^(F64|F32|TF32|F16|BF16|S32|U32|S8|U8|S4|U4)$/.test(p));
      return ty ? (FTY[ty] || "i32") : root === "DMMA" ? "f64" : "";
    }
    if (/^(F2I|F2IP|I2I|I2IP)$/.test(root)) {
      const d = parts.slice(1).find((p) => /^[SU](8|16|32|64)$/.test(p));
      return intTy(d ? [d] : [], /64$/.test(d || ""));
    }
    if (/^(F2F|F2FP|I2F|I2FP|D2F)$/.test(root)) {
      if (parts.some((p) => /^E\dM\d$/.test(p))) return "";          // fp8/fp4 packs: bytes
      return FTY[parts.slice(1).find((p) => FTY[p])] || (root === "F2FP" ? "f16x2" : "f32");
    }
    if (/BF16/.test(op)) return "bf16x2";
    if (/^(H[A-Z0-9]+2|HSET)/.test(root)) return parts.includes("F32") ? "f32" : "f16x2";
    if (/^D(ADD|MUL|FMA|MNMX|SETP?|RND)$/.test(root)) return "f64";
    if (/^(FLO|FSET)$/.test(root) && !parts.includes("BF")) return intTy(parts, false);
    if (/^(F[A-Z0-9]*|MUFU)$/.test(root)) return parts.includes("F64") ? "f64" : "f32";
    if (/^U[A-Z]/.test(root)) return opType(op.slice(1));
    if (root === "IMAD" && parts.includes("MOV")) return "";
    if (root === "CS2R") return parts.includes("32") ? "u32" : "u64";      // a 64-bit special register pair
    if (/^(I[A-Z0-9]*|LOP3?|SHF|SHL|SHR|LEA|BMSK|BREV|POPC|SGXT|S2R|S2UR|VIADD\w*|VIMNMX\w*|P2R|VOTE|MATCH|REDUX|LEPC)$/.test(root))
      return intTy(parts, parts.includes("WIDE") || parts.includes("64"));
    if (/^(LD[A-Z]*|ATOM[A-Z]*)$/.test(root)) {
      if (parts.some((p) => /^[SU](8|16)$/.test(p))) return intTy(parts, false);
      if (/^ATOM/.test(root) && parts.some((p) => /^(ADD|MIN|MAX|INC|DEC|AND|OR|XOR)$/.test(p)))
        return FTY[parts.find((p) => FTY[p])] || intTy(parts, parts.includes("64"));
    }
    return "";
  }
  // The format auto picks by opcode alone, where a word format can say it (lineinfo_split/sasstrace/page.py
  // auto_format is the same rule: tests/test_sasstrace_get_agent.py runs both); the tab types further (typesOf).
  function autoFormat(sass) {
    const t = opType(sass);
    return t === "f32" || t === "f16x2" || t === "bf16x2" ? t : "hex";
  }
  // Ops whose sources say nothing about a type: bitwise tricks on floats (abs, negate, sign), moves, selects.
  const UNTYPED_READ = /^U?(LOP3?|SHF|SHL|SHR|PRMT|BMSK|BREV|SGXT|SEL|MOV|MOV32I|SHFL|R2UR|P2R)$/;
  /** PURE: the type a reading row gives register `name` (R5, UR4), or null. A typed op reads its own type (a
   *  conversion its source type; an f64 op, IMAD.WIDE's addend and a .64 operand a pair, so R5 is read through
   *  R4.64); an address reads an integer; a move, a store's data, a bitwise op or an MMA fragment says nothing. */
  function readType(sass, name) {
    const m = /^(U?R)(\d+)$/.exec(name);
    if (!m) return null;
    const { parts, root } = opOf(sass), n = +m[2];
    const conv = /^(F2F|F2FP|F2I|F2IP|D2F|I2F|I2FP|I2I|I2IP)$/.test(root);
    const fl = parts.slice(1).filter((p) => FTY[p]), src = lastOf(parts, /^[SU](8|16|32|64)$/) || "";
    // a half op reads halves even when it writes .F32; FSET compares floats into an integer mask
    const own = /^(H[A-Z0-9]+2|HSET)/.test(root) ? (/BF16/.test(parts.join(".")) ? "bf16x2" : "f16x2")
      : root === "FSET" ? "f32"
      : !conv ? opType(sass) : /^I2/.test(root) ? intTy([src], /64$/.test(src))
      : root === "D2F" ? "f64" : FTY[root === "F2F" ? fl[1] : fl[fl.length - 1]] || "f32";
    const typed = own && !UNTYPED_READ.test(root) && !/MMA$/.test(root);
    // every source of an f64 op, or of a conversion from a 64-bit type, is a register pair
    const pairs = own === "f64" || (conv && WIDE.has(own));
    const ops = stripPredGuard(sourcesOf(sass)).split(",");
    for (let i = 0; i < ops.length; i++) {
      const re = /(desc\[|\[)?[-|!~]*\b(U?R)(\d+)((?:\.\w+)*)/g;
      for (let t; (t = re.exec(ops[i]));) {
        if (t[2] !== m[1]) continue;
        const k = +t[3], addr = !!t[1] || /\[[^\]]*$/.test(ops[i].slice(0, t.index));
        const desc = t[1] === "desc[";                     // a memory descriptor: a 64-bit integer pair
        const dot64 = desc || /\.64\b/.test(t[4]);
        let ty = addr ? (dot64 ? "u64" : "u32") : typed ? own : null;
        if (!ty) continue;
        const wideOp = dot64 || pairs || ty === "f64" || (/^U?IMAD$/.test(root) && parts.includes("WIDE") && i === ops.length - 1);
        if (WIDE.has(ty) && !wideOp) ty = ty[0] + "32";
        else if (dot64 && !WIDE.has(ty)) ty = ty === "f32" ? "f64" : ty[0] + "64";
        if (k === n || (WIDE.has(ty) && k === n - 1)) return ty;
      }
    }
    return null;
  }
  /** PURE: how many leading characters every lane's integer text shares, worth showing once (0: none). Long decimal
   *  addresses differ in their last digits; the rest would say the same thing in every lane. */
  function sharedHead(texts) {
    const L = texts.length > 1 ? texts[0].length : 0;
    if (L < 9 || !texts.every((t) => t.length === L && /^(-?\d+|0x[0-9a-f]+)$/.test(t))) return 0;
    let n = 0;
    while (n < L - 3 && texts.every((t) => t[n] === texts[0][n])) n++;
    return n >= 4 ? n : 0;
  }
  /** One 32-bit integer word, decimal (i32 signed) or unpadded hex. */
  function intText(word, ty, hex) {
    const w = word >>> 0;
    return hex ? "0x" + w.toString(16) : String(ty === "i32" ? w | 0 : w);
  }
  const _dv8 = typeof DataView === "function" ? new DataView(new ArrayBuffer(8)) : null;
  /** A register pair (lo, hi words) as f64, i64 or u64. */
  function wideText(lo, hi, ty, hex) {
    if (ty === "f64") {
      if (!_dv8) return "";
      _dv8.setUint32(0, lo >>> 0, true); _dv8.setUint32(4, hi >>> 0, true);
      return fmtF(_dv8.getFloat64(0, true));
    }
    const v = (BigInt(hi >>> 0) << 32n) | BigInt(lo >>> 0);
    return hex ? "0x" + v.toString(16) : String(ty === "i64" ? BigInt.asIntN(64, v) : v);
  }
  // An AR record is an async row's register as of its wait (docs/SASS_TRACE.md §3a).
  // A read record (inR, inP, inUR: the register before its row ran) is named by its register too.
  const destName = (r) => /^in/.test(String(r.kind)) ? String(r.kind).slice(2) + r.reg
    : r.kind === "R" || r.kind === "AR" ? "R" + r.reg : r.kind === "P" ? "P" + r.reg
    : r.kind === "UR" ? "UR" + r.reg : r.kind === "UP" ? "UP" + r.reg : (r.kind || "");
  const popcount = (m) => { let n = 0, x = m >>> 0; while (x) { n += x & 1; x >>>= 1; } return n; };
  // A TMA row's map record carries `tma` (docs/SASS_TRACE.md §3d): the map's fields and the bytes the copy moved.
  /** PURE: the few words a map record's row shows. */
  function tmaText(t) {
    if (!t) return "map not decoded";
    if (t.bytes == null) return `${t.op || "TMA"}: bytes not named`;
    // a copy of more rows than the decoder lists counts only the ranges of the rows it listed (its tip says so)
    return `${t.op} ${t.bytes} B in ${t.ranges_total}${t.listed ? "+" : ""} range${t.ranges_total === 1 && !t.listed ? "" : "s"}`;
  }
  /** PURE: the tip behind it: coordinates, fields, why, and the first ranges. */
  function tmaTip(t) {
    if (!t) return "the row table has no TMA form for this row";
    const f = t.fields, out = [];
    if (t.coords) out.push(`${t.op} at (${t.coords.join(", ")})`);
    if (t.why) out.push(t.why);
    if (f) out.push(`map ${f.address}: ${f.dtype}, dims [${f.dims}], byte strides [${f.strides}], box [${f.box || "not decoded"}], ` +
      `element strides [${f.element_strides}], swizzle ${f.swizzle}, fill ${f.oob_fill}, L2 promotion ${f.l2_promotion ?? "not learned"}`);
    if (t.bytes != null) {
      out.push(`${t.bytes} bytes in bounds` + (t.outside ? `, ${t.outside} of ${t.elements} elements outside the tensor` : ""));
      const p = t.pattern;
      if (p) out.push(`every byte: ${p.run} B at ${p.start}` + p.steps.map(([n, s]) => ` × ${n} every ${s} B`).join(""));
      out.push(...(t.ranges || []).map(([lo, hi]) => `[${lo}, ${hi})`));
      if (t.ranges_total > (t.ranges || []).length) {
        out.push(/* not a wait: an abbreviated value or static text. */ "…" + ` and ${t.ranges_total - t.ranges.length} more ranges`);
      }
      if (t.listed) out.push(`counted: ${t.listed}; the pattern above names every byte`);
    }
    return out.join("\n");
  }
  function regQuery(q) {
    const t = String(q || "").trim();
    if (!/^(u?r\d+|u?p\d+)$/i.test(t)) return null;
    // An odd register is also the high half of a 64-bit pair; a pair implied only by the opcode's type is not seen.
    const m = /^(u?r)(\d+)$/i.exec(t);
    const alt = m && +m[2] % 2 === 1 ? t + "|" + m[1] + (+m[2] - 1) + "\\.64" : t;
    return new RegExp("(^|[^A-Za-z0-9_])(" + alt + ")(?![A-Za-z0-9_])", "i");
  }
  // Destinations: the first operand and at most one predicate after it, two for IADD3's carries, SHFL's PT, Rd pair.
  function sourcesOf(sass) {
    const t = String(sass || "").trim();
    const g = GUARD_PRED_RE.exec(t), guard = g ? g[0] : "";
    const rest = t.slice(guard.length), sp = rest.search(/\s/);
    if (sp < 0) return guard;
    const op = rest.slice(0, sp), ops = rest.slice(sp + 1).split(",");
    let n = 1;
    const most = /^U?IADD3\b/.test(op) ? 3 : 2;
    if (/^SHFL\b/.test(op)) n = 2;
    else while (n < most && n < ops.length && /^\s*U?P(T|\d+)\s*$/.test(ops[n])) n++;
    return guard + ops.slice(n).join(",");
  }
  /** PURE: a C++ type (the splitter's part.dtype) as a value type: a pointer is a 64-bit address, a vector type
   *  types each register (float4: f32), long and size_t are 64-bit (LP64); "" when it says nothing. */
  function cType(dt) {
    const t = String(dt || "").replace(/\b(const|volatile|__restrict__)\b/g, " ").replace(/\s+/g, " ").trim();
    if (!t) return "";
    if (t.includes("*")) return "u64";
    if (/^float[1-4]?$/.test(t)) return "f32";
    if (/^double[1-4]?$/.test(t)) return "f64";
    if (/^(__)?half2?$/.test(t)) return "f16x2";
    if (/bfloat16/.test(t)) return "bf16x2";
    const wide = /\b(size_t|ptrdiff_t|long|u?int64_t)\b/.test(t);
    if (/\b(unsigned|size_t|uint\w*|uchar|ushort)\b/.test(t)) return wide ? "u64" : "u32";
    if (/\b(int\w*|long|short|char|signed|bool|ptrdiff_t)\b/.test(t)) return wide ? "i64" : "i32";
    return "";
  }
  const pairLoad = (sass) => { const { parts, root } = opOf(sass); return /^LDCU?$/.test(root) && parts.includes("64"); };
  const INT32 = new Set(["i32", "u32"]);
  /** PURE: a reader that takes a register as half of a 64-bit integer: the low half feeds a carry out (IADD3 Rd, P0,
   *  ..; LEA Rd, P0, ..), the high half a carry in (.X, .EX) or a 64-bit shift (.U64, .S64). */
  function wideHalf(sass) {
    const { parts, root } = opOf(sass);
    if (parts.some((p) => /^(X|EX|U64|S64)$/.test(p))) return true;
    // a carry out: an add's second destination (a compare's second predicate is no carry)
    return /^U?(IADD3|LEA)$/.test(root)
      && /^\S+\s+[^,]+,\s*U?P[0-6]\s*,/.test(stripPredGuard(sass).trim());
  }
  // a word whose f32 reading is a denormal or a NaN (a small or a negative integer) holds no float; an infinity may
  const notFloat = (w) => { const e = (w >>> 23) & 0xff; return (w & 0x7fffff) !== 0 && (e === 0 || e === 0xff); };
  // Rows whose value is their sub-expression's: data loads and shuffles (a constant-bank load is a parameter, a
  // pointer or a descriptor, often attributed to the expression that uses it, so not those).
  const CTYPED = /^(LD|LDG|LDS|LDL|LDSM|SHFL)$/;
  /** PURE: the registers a row reads with a type, {name -> type}: each register token's own name, and the high half
   *  of a pair operand (readType says which). */
  function readsOf(sass) {
    const out = new Map();
    for (const t of stripPredGuard(sourcesOf(sass)).matchAll(/\b(U?R)(\d+)/g))
      for (const name of [t[1] + t[2], t[1] + (+t[2] + 1)]) {
        if (out.has(name)) continue;
        const ty = readType(sass, name);
        if (ty) out.set(name, ty);
      }
    return out;
  }
  /** PURE: each record's value type by seq, {ty, by?, ctype?, ptr?, guess?, half?, mate?}: its opcode's type; else
   *  the type the first later record's row reads it as, before a write replaces it (`by`, one backward pass over the
   *  loaded records); else, for a data load or a shuffle, its sub-expression's C++ type (`dtypeOf(row)`); else, for a
   *  64-bit constant load, a pointer (`ptr`, u64); else a marked guess, an integer. A 64-bit constant load read as
   *  32-bit integers is a pointer only when a reader takes a half through a carry (wideHalf), else two integers; a
   *  half nothing reads guesses its other half's type, an integer when its bits are no float. A pair type on R2k and
   *  R2k+1 of one execution (consecutive records of one row) joins them (`half` lo/hi): the low record shows the 64
   *  bits unless the 64-bit setting shows halves, or the row is a 128-bit load (`quad`, four 32-bit words). */
  function typesOf(rows, metaOf, dtypeOf) {
    const out = new Map(), ctypes = new Map(), ops = new Map(), reads = new Map(), pls = new Map();
    const memo = (m, row, f) => { if (!m.has(row)) m.set(row, f((metaOf(row) || {}).sass)); return m.get(row); };
    const slot = (r) => ((metaOf(r.row) || {}).slots || []).findIndex((x) =>
      String(x.kind).toUpperCase() === String(r.kind).toUpperCase() && x.reg === r.reg);
    // one execution of a row is consecutive records in its slot order; it reads before it writes
    const sameRun = (a, b) => a.row === b.row && b.seq === a.seq + 1 && slot(a) < slot(b);
    const next = new Map(), first = new Array(rows.length);
    for (let i = rows.length - 1; i >= 0; i--) {
      const r = rows[i];
      const name = r.kind === "AR" ? "R" + r.reg : r.kind === "R" || r.kind === "UR" ? destName(r) : null;
      if (name) { first[i] = next.get(name) || null; next.set(name, null); }
      if (i === 0 || !sameRun(rows[i - 1], r))
        for (const [n, ty] of memo(reads, r.row, readsOf)) next.set(n, { ty, by: r });
    }
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i];
      if (r.kind === "P" || r.kind === "UP") { out.set(r.seq, { ty: "pred" }); continue; }
      if (r.kind !== "R" && r.kind !== "UR" && r.kind !== "AR") continue;
      let ty = memo(ops, r.row, opType), by = null, ctype = null, guess = false;
      // a 64-bit constant load is mostly a pointer parameter, read half by half by LEA, LEA.HI.X or IADD3.X: an
      // integer reader through a carry keeps it a u64 (other integer readers: an int2, two i32); a float reader (a
      // double or a float2 parameter) or else its part's 64-bit C++ type overrides that
      const pl = !ty && memo(pls, r.row, pairLoad);
      // the other half's reader: the same run's adjacent record
      const mate = pl ? [rows[i - 1], rows[i + 1]].map((x, k) => x && (k ? sameRun(r, x) : sameRun(x, r))
        ? first[i + 2 * k - 1] : null).find(Boolean) : null;
      const ints = pl ? [first[i], mate].filter((f) => f && INT32.has(f.ty)) : [];
      const ptr = ints.some((f) => wideHalf((metaOf(f.by.row) || {}).sass));
      if (!ty && first[i] && !(ptr && INT32.has(first[i].ty))) ({ ty, by } = first[i]);
      // a half nothing reads: a guess from the other half's reader (a float2, an int2), an integer when its bits are
      // no float (a {float, int} pair)
      else if (!ty && mate && !ptr && !WIDE.has(mate.ty)) {
        by = mate.by; guess = true;
        ty = /^(f32|f16x2|bf16x2)$/.test(mate.ty) && Array.isArray(r.lanes) && r.lanes.some(notFloat) ? "i32" : mate.ty;
      }
      if (!ty && dtypeOf && !ints.length && (pl || CTYPED.test(opOf((metaOf(r.row) || {}).sass).root))) {
        if (!ctypes.has(r.row)) ctypes.set(r.row, dtypeOf(r.row) || null);
        ty = cType(ctypes.get(r.row));
        if (pl && !WIDE.has(ty)) ty = "";
        if (ty) ctype = ctypes.get(r.row);
      }
      if (!ty && pl) { out.set(r.seq, { ty: "u64", ptr: true }); continue; }
      out.set(r.seq, ty ? Object.assign({ ty, by, ctype: ty && !by ? ctype : null }, guess ? { guess } : {})
        : { ty: "i32", guess: true });
    }
    for (let i = 0; i < rows.length; i++) {
      const r = rows[i], t = out.get(r.seq), nx = rows[i + 1], nt = nx && out.get(nx.seq);
      if (!t || !WIDE.has(t.ty) || t.half) continue;
      if (r.reg % 2 === 0 && nt && nx.seq === r.seq + 1 && nx.row === r.row && nx.kind === r.kind && nx.reg === r.reg + 1
          && nt.ty === t.ty) {
        // a 128-bit load's pairs always show as its four 32-bit words (`quad`), whatever the 64-bit setting says
        const quad = /\.128\b/.test((metaOf(r.row) || {}).sass || "");
        t.half = "lo"; t.mate = nx;
        if (quad) t.quad = true;
        out.set(nx.seq, Object.assign({}, nt, { half: "hi", mate: r }, quad ? { quad } : {}));
      } else t.half = "alone";
    }
    // A read record holds what its register's last write left, so it takes that write's type; a half of a pair, a
    // wide value, or a register no loaded record wrote stays hex. Rows left unrecorded may write in between: a guess.
    const lastWrite = new Map();
    for (const r of rows) {
      const k = String(r.kind);
      if (k === "inP") out.set(r.seq, { ty: "pred" });
      else if (/^in/.test(k)) {
        const w = r.addr ? null : lastWrite.get(destName(r));
        if (w && !w.half && w.ty !== "pred" && !WIDE.has(w.ty)) out.set(r.seq, { ty: w.ty, by: w.by || null, guess: true });
      } else if (out.has(r.seq)) lastWrite.set(destName(r), out.get(r.seq));
    }
    return out;
  }

  const CSS =  `
.st-ctl { display:flex; flex-wrap:wrap; gap:6px 12px; align-items:center; margin:4px 0; font-size:max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1))); }
.st-ctl label, .st-ctl .st-nofetch { display:inline-flex; gap:4px; align-items:center; color: var(--muted); }
.st-ctl input, .st-ctl select { font: inherit; }
/* the theme's button and text box, not the browser's grey ones: this widget may be
   hosted where only theme.css is loaded, so it styles its own controls; the jump button wears the panes' header face
   (toolbar.css button.jump-btn) */
.st-ctl button:not(.jump-btn), .st-note button.st-more, button.st-keepall, button.st-later { box-sizing: border-box; font: inherit; min-height: 24px; padding: 2px 10px; cursor: pointer;
  color: var(--fg); background: var(--panel); border: 1px solid var(--border); border-radius: 6px; }
/* inside a line of text: the line's own height, so the facts around it do not move */
button.st-keepall, button.st-later { min-height: 0; padding: 0 8px; line-height: 14px; vertical-align: 1px; }
.st-ctl button:not(.jump-btn):hover:not(:disabled), .st-note button.st-more:hover:not(:disabled), button.st-keepall:hover, button.st-later:hover { border-color: var(--accent); color: var(--accent); }
.st-ctl button:disabled, .st-ctl select:disabled, .st-ctl input:disabled, .st-note button.st-more:disabled { opacity: .45; cursor: default; }
.st-ctl button:focus-visible, .st-note button.st-more:focus-visible, button.st-keepall:focus-visible, button.st-later:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
.st-ctl input:not([type="checkbox"]) { color: var(--fg); background: var(--bg2); border: 1px solid var(--border);
  border-radius: 6px; padding: 3px 7px; }
.st-ctl input::placeholder { color: var(--muted2); }
.st-ctl input.st-lanes { width: 7em; }
.st-ctl input.st-search { width: 12em; }
.st-note { color: var(--muted); font-size:max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); margin: 2px 0; }
.st-note.st-warn, .st-note .st-warn { color: var(--warn); }
.st-map-table { border-collapse: collapse; margin: 4px 0; }
.st-map-table th, .st-map-table td { padding: 2px 10px 2px 0; text-align: left; border-bottom: 1px solid var(--border); }
.st-map-table th { color: var(--muted); font-weight: normal; }
.st-map-table td.st-num { text-align: right; font-variant-numeric: tabular-nums; }
.st-map-table td.st-map-ranges { font-family: var(--mono, monospace); color: var(--muted); }
.st-notes > summary { cursor: pointer; color: var(--muted); font-size: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))); margin: 2px 0; }
.st-empty { padding: 6px 4px; line-height: 1.4; font-size:max(min(12px, var(--chrome-floor, 10px)), calc(12px * var(--chrome-scale, 1))); color: var(--muted); max-width: 90ch; }
.st-empty b { color: var(--fg); }
/* the scroller is the size container: the SASS column grows with the pane (T14) */
.st-wrap { overflow:auto; max-height: max(220px, 62vh); container-type: inline-size; }
.st-wrap:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
/* the keyboard cursor: the arrows focus the record row itself, so the rule keys on focus
   within the scroller, and the row's own ring (broken lines over the sticky cells) goes */
.st-wrap:focus-within tr.st-act > td { box-shadow: inset 0 1px 0 var(--accent), inset 0 -1px 0 var(--accent); }
.st-tab tr:focus { outline: none; }
.st-tab { border-collapse: separate; border-spacing: 0; font: max(min(11px, var(--chrome-floor, 10px)), calc(11px * var(--chrome-scale, 1))) ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; white-space: nowrap; font-variant-numeric: tabular-nums; }
/* border-box here, not only from style.css: a host that loads theme.css alone
   must size the SASS column as the sticky dest offset below assumes */
.st-tab th, .st-tab td { box-sizing: border-box; padding: 1px 6px; border-bottom: 1px solid var(--border); text-align: right; }
.st-tab th { position: sticky; top: 0; z-index: 2; background: var(--panel); color: var(--muted); font-weight: normal; }
.st-tab th.st-lane { min-width: 3ch; }
/* a column's name hides it (a + chip over the table shows it again); its right edge resizes it */
.st-tab th button.st-hide { font: inherit; color: inherit; background: none; border: 0; padding: 0; cursor: pointer; }
.st-tab th button.st-hide:hover { color: var(--fg); text-decoration: line-through; }
.st-tab th .st-rsz { position: absolute; top: 0; right: 0; width: 6px; height: 100%; cursor: col-resize; touch-action: pinch-zoom; }
.st-tab th .st-rsz:hover, .st-tab th .st-rsz.st-rsz-on { background: color-mix(in srgb, var(--accent) 45%, transparent); }
.st-ctl .st-hidden { display: inline-flex; flex-wrap: wrap; gap: 4px; }
.st-ctl button.st-unhide { padding: 0 7px; border-radius: 999px; }
/* the SASS text and its destination stay on screen while the 32 lanes scroll */
/* ${/* not a wait: an action label, input hint or layout measurement. */ "..."} as wide as a third of the pane, from 30ch to 52ch: a whole SASS line
   (most are under 48 characters) at 1366 and up, the lanes still the rest;
   a longer line ends in an ellipsis and its hover holds it (T14) */
.st-tab { --st-sassw: clamp(30ch, 32cqi, 52ch); }
.st-tab td.st-sass, .st-tab th.st-sass { position: sticky; left: 0; z-index: 1; background: var(--panel);
  text-align: left; width: var(--st-sassw); min-width: var(--st-sassw); max-width: var(--st-sassw);
  overflow: hidden; text-overflow: ellipsis; }
/* the cells are border-box, so the SASS column is --st-sassw wide
   padding included; the old + 12px left a 12 px slot the lanes showed through */
.st-tab td.st-dest, .st-tab th.st-dest { position: sticky; left: var(--st-sassw); z-index: 1; background: var(--panel);
  text-align: left; min-width: 5ch; border-right: 2px solid var(--border); }
.st-tab th.st-sass, .st-tab th.st-dest { z-index: 3; }
.st-tab tr.st-rec { cursor: pointer; }
.st-tab tr.st-rec:hover, .st-tab tr.st-rec:hover td.st-sass, .st-tab tr.st-rec:hover td.st-dest { background: color-mix(in srgb, var(--accent) 12%, var(--panel)); }
.st-tab tr.st-pin, .st-tab tr.st-pin td.st-sass, .st-tab tr.st-pin td.st-dest { background: color-mix(in srgb, var(--accent) 22%, var(--panel)); }
.st-tab tr.st-lit td { box-shadow: inset 0 -1px 0 var(--ktf, var(--accent)); }
.st-tab tr.st-lit td.st-sass { color: var(--ktf, var(--accent)); }
.st-ctl button.st-copied, .st-ctl button.st-copied:hover:not(:disabled) { color: var(--ok); border-color: var(--ok); }
.st-tab td.st-off { color: var(--muted); font-style: italic; }
.st-tab td.st-none { color: var(--muted2); }
.st-tab td.st-note-cell { text-align: left; color: var(--muted); }
/* follow a register: its writes are marked, its name lit in every row */
.st-tab button.st-follow { font: inherit; color: inherit; background: none; border: 0; padding: 0; cursor: pointer;
  text-decoration: underline dotted; text-underline-offset: 2px; }
.st-tab button.st-follow:hover, .st-tab button.st-follow:focus-visible { color: var(--accent); }
.st-tab .st-at { color: var(--muted); margin-left: 2px; }
.st-tab mark.st-reg { background: color-mix(in srgb, var(--accent) 28%, transparent); color: inherit; border-radius: 2px; }
.st-tab tr.st-w td.st-dest { color: var(--accent); font-weight: 600; }
/* a value's type after its register (? = guessed; lo and hi: a half of a 64-bit value) */
.st-tab .st-ty { color: var(--muted); font-size: 0.85em; margin-left: 4px; }
.st-tab .st-ty.st-guess { font-style: italic; }
.st-tab td.st-old { color: var(--muted); text-decoration: underline dotted; text-underline-offset: 2px; }
/* lanes that agree: one value; U = a uniform register (one by construction), = = lanes that happen to agree */
.st-tab td.st-same { text-align: left; }
.st-tab td.st-same > .st-sv { display: inline-block; position: sticky; left: var(--st-l0, 0px); }
.st-tab .st-mk { display: inline-block; min-width: 1.4ch; margin-right: 6px; padding: 0 3px; border-radius: 3px;
  text-align: center; color: var(--muted); }
.st-tab .st-mk-u { background: color-mix(in srgb, var(--accent) 26%, transparent); color: var(--fg); }
/* the leading digits every lane shares: quiet in the first lane, an ellipsis in the others (still copied) */
.st-tab .st-pre { color: var(--muted); }
.st-tab .st-pre.st-cut { display: inline-block; width: 1ch; overflow: hidden; vertical-align: top; }
.st-tab .st-pre.st-cut::before { content: "${/* not a wait: an action label, input hint or layout measurement. */ "…"}"; display: inline-block; width: 1ch; }
/* one of several SASS rows of its sub-expression */
.st-tab .st-of { color: var(--muted); font-size: 0.85em; margin-left: 4px; cursor: help; }
/* the row's sub-expression (its source line, grey, when it has none of its own) and its file:line, each cut to a
   width that leaves the first lanes on screen, with the whole text in the hover; a long path loses its start, never
   its line number */
.st-tab td.st-src, .st-tab th.st-src, .st-tab td.st-where, .st-tab th.st-where { text-align: left; }
.st-tab td.st-src.st-line, .st-tab td.st-where { color: var(--muted); }
.st-tab .st-clip { display: inline-block; vertical-align: top; max-width: 32ch; overflow: hidden; text-overflow: ellipsis; }
.st-tab td.st-where .st-clip { max-width: 24ch; direction: rtl; }
.st-ctl button.st-state[aria-pressed="true"] { background: color-mix(in srgb, var(--accent) 26%, var(--panel)); color: var(--fg); }
.st-tab a.st-sub { color: var(--accent); text-decoration: none; }
.st-tab a.st-sub:hover, .st-tab a.st-sub:focus-visible { text-decoration: underline; }
.st-tab .st-dim { color: var(--muted); }
.st-tab tr.st-now td.st-dest { color: var(--accent); font-weight: 600; }
.st-note button.st-step { font: inherit; line-height: 1.2; padding: 0 6px; margin: 0 2px 0 0; cursor: pointer; color: var(--fg);
  background: none; border: 1px solid var(--border); border-radius: 3px; }
.st-note button.st-step:hover, .st-note button.st-step:focus-visible { border-color: var(--accent); }
.st-note button.st-step + span { margin-left: 4px; }
.st-tab tr.st-now > td { background: color-mix(in srgb, var(--accent) 10%, var(--panel)); }
`;

  // The format select: auto with integers in decimal (the default) or hex, then one word format for every value.
  const FORMATS = [["auto", "auto · dec"], ["auto-hex", "auto · hex"], ["hex", "raw hex"], ["u32", "u32"],
                   ["i32", "i32"], ["f32", "f32"], ["f16x2", "f16x2"], ["bf16x2", "bf16x2"]];
  // The record table's named columns, left to right, before the lanes: file:line and source only when the host joins
  // rows to the source. A column's name hides it, a + chip over the table shows it again, and its header's right edge
  // resizes it (the host keeps both in sasstrace.columns: {hidden, widths}; "lane" is every lane's width).
  const COLS = [["where", "file:line"], ["src", "source"], ["n", "#"], ["row", "row"], ["sass", "SASS"],
                ["dest", "dest"], ["act", "active"]];
  const COL_MIN = 24;
  // A row's number as the SASS pane's gutter shows it. A record's `row` is its original row's index, counted from 0,
  // and the gutter counts the same rows from 1 (panes_sass.js instructionNumber), so the table, its tips and its find
  // all say index + 1: the row the SASS pane, the Timeline and the NCU profile call #19 is row 19 here too.
  const rowNo = (idx) => +idx + 1;
  // The dead profile's rows it had no free registers for (the document's `untraced`, docs/SASS_TRACE.md §5): one
  // plain line, so a row with no records reads as not traced rather than as never run.
  function untracedLine(list) {
    if (!Array.isArray(list) || !list.length) return "";
    const rows = [...new Set(list.map((u) => +u.row))].sort((a, b) => a - b);
    const named = rows.slice(0, 5).map((r) => "#" + rowNo(r)).join(", ") + (rows.length > 5 ? /* not a wait: an abbreviated value or static text. */ ", …" : "");
    return `${group(rows.length)} row${rows.length === 1 ? " was" : "s were"} not traced: too few free registers ` +
           `there for a record (${named})`;
  }
  let INSTANCES = 0;                 // row ids are per widget
  function create(opts) {
    opts = opts || {};
    const UID = "st" + (++INSTANCES);
    // The region is the one tab stop: the arrows move it, Enter or Space pins it.
    let ACT = null;
    const hostEl = opts.hostEl;
    if (!hostEl) throw new Error("SassTrace.create: missing hostEl");
    const metaEl = opts.metaEl || null;
    // The host's words for why no other page of a capture can load here, or "" (the visitor preview, whose snapshot
    // holds a capture's first page only). With words, the warp, lanes and load-more controls are greyed, and the words
    // stand where "show lanes" was.
    const noFetch = () => (typeof opts.noFetch === "function" && opts.noFetch()) || "";
    if (metaEl) metaEl.onclick = (e) => {
      if (e.target.closest(".st-keepall") && keepAll()) opts.onRecapture(OPTS.lost.keep_all);
      if (e.target.closest(".st-later") && laterStep()) OutputPane.openOptions("sasstrace", { focus: "sasstrace.keep" });
    };
    let DOC = null, PAGE = null, ROWS = [], OPTS = {}, FMT = "auto", SEARCH = "", PIN = null;
    let busyStartedAt = 0;
    let LANES_TEXT = "", BUSY = false, LIT_PC = null, FETCH_ERR = null, PENDING = null, INFLIGHT = null;
    let PAINTED_WHY = "";   // the host's noFetch words as the last full paint showed them
    // INTF: how auto shows integers (dec | hex); TYPES: typesOf(ROWS); STATE: the register-state view; JUMP: the
    // host's jump choice (hover | select | never), its button shown only when the host takes onJump.
    let INTF = "dec", TYPES = new Map(), TYPES_OF = null, STATE = false, JUMP = "select";
    // WIDE64: a register pair shows as one 64-bit value (else two 32-bit halves); HIDE: the hidden columns; WIDTHS:
    // the resized ones, in px (COLS)
    let WIDE64 = true, HIDE = new Set(), WIDTHS = {};
    let SACT = null;                   // the keyboard's register row in the state view (ACT stays the records')
    // The latest capture wins (Panes.latest): setData supersedes a page in flight for an older one, dropped on arrival.
    const CAPTURES = Panes.latest();
    let bodyTimer = null, disposed = false;
    // L0: the --st-l0 the last table measured (stickLeft); PAINTED_Q: the find text the body on screen was painted for;
    // PAINTED_SUBS: the host's sub-expression answers (pc -> subexpr) the rows on screen were painted with.
    let L0 = "", PAINTED_Q = null, PAINTED_SUBS = null;
    const rowByIdx = new Map();       // original row index -> doc.rows entry
    const rowBySeq = new Map();       // seq -> record in ROWS
    let trBySeq = new Map(), trsByPc = new Map(), pinnedTr = null, actTr = null, litTrs = [];
    function rebuildRowBySeq() {
      rowBySeq.clear();
      for (const r of ROWS) rowBySeq.set(r.seq, r);
    }
    function indexTbody(tbody) {
      trBySeq = new Map();
      trsByPc = new Map();
      pinnedTr = null; actTr = null; litTrs = [];
      if (!tbody || !tbody.children) return;
      for (const tr of tbody.children) {
        if (!tr || !tr.classList || !tr.classList.contains("st-rec")) continue;
        const seq = +tr.dataset.seq;
        if (Number.isFinite(seq)) trBySeq.set(seq, tr);
        const pc = +tr.dataset.pc;
        if (Number.isFinite(pc)) {
          let a = trsByPc.get(pc);
          if (!a) trsByPc.set(pc, (a = []));
          a.push(tr);
        }
        if (tr.classList.contains("st-pin")) pinnedTr = tr;
        if (tr.classList.contains("st-act")) actTr = tr;
        if (tr.classList.contains("st-lit")) litTrs.push(tr);
      }
    }

    function ensureCss() {
      if (typeof document === "undefined" || document.getElementById("stStyle")) return;
      const st = document.createElement("style");
      st.id = "stStyle"; st.textContent = CSS;
      document.head.appendChild(st);
    }
    // setFormat(null, "hex") changes only how auto shows integers.
    const fmtChoice = () => (FMT === "auto" ? (INTF === "hex" ? "auto-hex" : "auto") : FMT);
    function setFormat(f, ints) {
      f = f == null ? FMT : (f || "auto");
      ints = ints === "hex" || ints === "dec" ? ints : INTF;
      if (f === FMT && ints === INTF) return;
      FMT = f; INTF = ints; render();
    }
    // the host's jump choice (hover | select | never), shown as the panes' jump button (app_source.js JumpButton)
    function setJump(v) { if (v === JUMP) return; JUMP = v; render(); }
    const JUMP_TIPS = {
      hover: "Hovering a record moves the Source pane to its sub-expression; click for select jump",
      select: "Only a click on a record moves the Source pane; click for no jump",
      never: "A click on a record lights its source without moving the pane; click for hover jump" };
    function jumpButtonHtml() {
      const J = typeof window !== "undefined" ? window.JumpButton : null;
      if (typeof opts.onJump !== "function" || !J || !J.WORDS[JUMP]) return "";
      return `<button type="button" class="jump-btn st-jumpbtn" data-v="${JUMP}" title="${esc(JUMP_TIPS[JUMP])}" ` +
        `data-tip="help" aria-label="SASS trace: ${J.NAMES[JUMP]}. Click to change.">${J.faceHtml(JUMP)}</button>`;
    }
    // "64": a pair shows as one 64-bit value on its low record; "32": each register's 32-bit half on its own.
    function setWide(v) {
      v = v !== "32";
      if (v === WIDE64) return;
      WIDE64 = v;
      // a pin or cursor on a high record that now folds moves to its row, the low record
      const low = (seq) => { const t = TYPES.get(seq); return t && t.half === "hi" && joined(t) ? t.mate.seq : seq; };
      if (PIN && low(PIN.seq) !== PIN.seq) { const r = ROWS.find((x) => x.seq === low(PIN.seq)); if (r) PIN = info(r); }
      if (ACT != null) ACT = low(ACT);
      render();
    }
    // The pair shows as one value: its high record folds into the low one's row, as an address's high word does.
    const joined = (t) => FMT === "auto" && WIDE64 && !!t && (t.half === "lo" || t.half === "hi") && !t.quad;
    const folds = (t) => !!t && t.half === "lo" && joined(t);         // the low record, which shows the 64 bits
    /** The host's {hidden: [ids], widths: {id: px}}; an unknown id is dropped. */
    function setColumns(cfg) {
      cfg = cfg && typeof cfg === "object" ? cfg : {};
      const known = (k) => COLS.some(([c]) => c === k);
      const h = new Set((Array.isArray(cfg.hidden) ? cfg.hidden : []).map(String).filter(known));
      const w = {};
      for (const [k, v] of Object.entries(cfg.widths && typeof cfg.widths === "object" ? cfg.widths : {}))
        if ((k === "lane" || known(k)) && +v > 0) w[k] = Math.max(COL_MIN, Math.round(+v));
      if ([...h].join() === [...HIDE].join() && JSON.stringify(w) === JSON.stringify(WIDTHS)) return;
      HIDE = h; WIDTHS = w; keepScroll(render);
    }
    const saveColumns = () => { if (typeof opts.onColumns === "function") opts.onColumns({ hidden: [...HIDE], widths: Object.assign({}, WIDTHS) }); };
    // the source columns exist only when the host joins rows to the source
    const hasCol = (k) => typeof opts.subexpr === "function" || (k !== "where" && k !== "src");
    const colsShown = () => COLS.filter(([k]) => !HIDE.has(k) && hasCol(k));
    const colName = (k, state) => (state && k === "sass" ? "last written or read by" : state && k === "dest" ? "register"
      : (COLS.find(([c]) => c === k) || [k, k])[1]);
    // A repaint builds a new scroller: it keeps the place of the one it replaces.
    function keepScroll(paint) {
      const w = hostEl.querySelector ? hostEl.querySelector(".st-wrap") : null, top = w ? w.scrollTop : 0, left = w ? w.scrollLeft : 0;
      paint();
      const v = hostEl.querySelector ? hostEl.querySelector(".st-wrap") : null;
      if (v && (top || left)) { v.scrollTop = top; v.scrollLeft = left; }
    }
    function columnsChanged() { keepScroll(render); saveColumns(); }
    // The SASS column's width (it is sticky, and dest sticks right of it): a hidden one takes none.
    const sassWidth = () => (HIDE.has("sass") ? "0px" : WIDTHS.sass > 0 ? WIDTHS.sass + "px" : "");
    // The resized columns, by their place among the shown ones; the lanes are every cell after them but a spanning one.
    function widthCss() {
      const cols = colsShown(), id = `#${UID}-t`, out = [];
      const fix = (sel, w) => `${sel} { width: ${w}px; min-width: ${w}px; max-width: ${w}px; overflow: hidden; text-overflow: ellipsis; }`;
      cols.forEach(([k], i) => {
        if (k === "sass" || !(WIDTHS[k] > 0)) return;
        const sel = `${id} > * > tr > :nth-child(${i + 1})`;
        out.push(fix(sel, WIDTHS[k]), `${sel} .st-clip { max-width: 100%; }`);
      });
      if (WIDTHS.lane > 0) out.push(fix(`${id} > * > tr > :nth-child(n+${cols.length + 1}):not([colspan])`, WIDTHS.lane));
      return out.join("\n");
    }
    function applyWidths() {
      const st = hostEl.querySelector ? hostEl.querySelector("style.st-colw") : null, tab = hostEl.querySelector ? hostEl.querySelector("table.st-tab") : null;
      if (st) st.textContent = widthCss();
      if (tab && tab.style) { const v = sassWidth(); if (v) tab.style.setProperty("--st-sassw", v); else tab.style.removeProperty("--st-sassw"); }
      const wrap = hostEl.querySelector ? hostEl.querySelector(".st-wrap") : null;
      if (wrap) stickLeft(wrap);
      if (EDGES) EDGES.update();
    }
    // A drag on a header's right edge sets its column's width; a double-click forgets it.
    function startResize(e, h) {
      const th = h.closest("th"), k = h.dataset.col;
      if (!th || e.button !== 0) return;
      e.preventDefault(); e.stopPropagation();
      const x0 = e.clientX, w0 = th.getBoundingClientRect().width;
      if (h.setPointerCapture) try { h.setPointerCapture(e.pointerId); } catch (err) { /* a synthetic event */ }
      h.classList.add("st-rsz-on");
      const move = (ev) => { WIDTHS[k] = Math.max(COL_MIN, Math.round(w0 + ev.clientX - x0)); applyWidths(); };
      const up = () => {
        h.removeEventListener("pointermove", move); h.removeEventListener("pointerup", up); h.removeEventListener("pointercancel", up);
        h.classList.remove("st-rsz-on");
        saveColumns();
      };
      h.addEventListener("pointermove", move); h.addEventListener("pointerup", up); h.addEventListener("pointercancel", up);
    }
    if (hostEl.addEventListener) {
      // the next column slides under the pointer, so a second click right after the first is not a second hide
      let hidAt = 0;
      hostEl.addEventListener("click", (e) => {
        const b = e.target && e.target.closest ? e.target.closest("th button.st-hide") : null;
        if (!b) return;
        e.stopPropagation();
        if (Date.now() - hidAt < 400) return;
        hidAt = Date.now();
        HIDE.add(b.dataset.col); columnsChanged();
      });
      hostEl.addEventListener("pointerdown", (e) => {
        const h = e.target && e.target.closest ? e.target.closest("th .st-rsz") : null;
        if (h) startResize(e, h);
      });
      hostEl.addEventListener("dblclick", (e) => {
        const h = e.target && e.target.closest ? e.target.closest("th .st-rsz") : null;
        if (!h || !(h.dataset.col in WIDTHS)) return;
        delete WIDTHS[h.dataset.col]; applyWidths(); saveColumns();
      });
    }
    // A register matches by whole name where written or read (R5 is not R50).
    function matches(r, q, t = TYPES.get(r.seq)) {   // (a register: written here, or read by sourcesOf)
      if (r.addrHalf) return false;      // shown in its address's row
      if (t && t.half === "hi" && joined(t)) return false;   // shown in its low half's row, as 64 bits
      if (!q) return true;
      const m = rowByIdx.get(r.row) || {};
      // a 64-bit value's row is found by either register
      const d = destName(r).toLowerCase(), d2 = folds(t) ? destName(t.mate).toLowerCase() : d;
      if (q.startsWith("row ")) {
        // An AR record is found at either row, each by the number the table shows.
        const want = q.slice(4).trim();
        return String(rowNo(r.row)) === want || (r.kind === "AR" && (m.slots || []).some(
          (s) => s.kind === "AR" && s.reg === r.reg && String(rowNo(s.wait)) === want));
      }
      const reg = regQuery(q);
      if (reg) return d === q || d2 === q || reg.test(sourcesOf(m.sass));
      return d === q || d2 === q || (m.sass || "").toLowerCase().includes(q) || d.includes(q);
    }
    function setSearch(s) { SEARCH = String(s || ""); renderBody(); }
    // Where Shift+Tab goes from inside a one-stop region.
    function stopBefore(el) {
      const SEL = 'a[href], button:not([disabled]), input:not([disabled]):not([type="hidden"]), '
        + 'select:not([disabled]), textarea:not([disabled]), summary, [tabindex]';
      let best = null;
      for (const c of document.querySelectorAll(SEL)) {
        if (c === el || el.contains(c)) break;          // document order: el is next
        if (c.tabIndex < 0 || !c.getClientRects().length || c.closest("[inert]")) continue;
        let shut = false;
        for (let d = c.closest("details"); d && !shut; d = d.parentElement && d.parentElement.closest("details"))
          shut = !d.open && c !== d.querySelector(":scope > summary");
        if (!shut) best = c;
      }
      return best;
    }
    function followReg(name) {
      const box = hostEl.querySelector ? hostEl.querySelector(".st-search") : null;
      if (box && "value" in box) box.value = name;
      setSearch(name);
      // The pressed button is gone with the old rows: focus the find box.
      if (box && typeof box.focus === "function") box.focus();
    }
    function info(r) {
      const meta = rowByIdx.get(r.row) || {};
      return { pc: meta.pc != null ? meta.pc : null, row: r.row, seq: r.seq,
               sass: meta.sass || "", dest: destName(r), warp: PAGE ? PAGE.warp : null };
    }
    function setData(doc, page, o) {
      if (disposed) return;
      CAPTURES.cancel(); BUSY = false; FETCH_ERR = null; PENDING = null; INFLIGHT = null;
      DOC = doc || null; OPTS = o || {}; PIN = null; ACT = null; SACT = null;
      rowByIdx.clear();
      for (const e of (DOC && DOC.rows) || []) rowByIdx.set(e.idx, e);
      setPage(page);
    }
    // The note alone changes, so the rows, the page and the reader's place stay. `chip`: the host's markup that says it
    // on the capture line instead (another build's capture), else the note says it.
    function setStale(why, chip) {
      if (disposed) return;
      OPTS = Object.assign({}, OPTS, { stale: why || null, staleChip: chip || null });
      render();
    }
    const metaOf = (i) => rowByIdx.get(i);
    // the C++ type of a row's sub-expression, from the host's SASS listing (null when it holds another function)
    const dtypeOf = (i) => {
      const m = rowByIdx.get(i);
      if (!m || m.pc == null || typeof opts.subexpr !== "function") return null;
      try { const s = opts.subexpr(m.pc, m.sass); return (s && s.dtype) || null; } catch (e) { return null; }
    };
    // the lanes box says the page's lanes, dropping an edit not sent
    const lanesOfPage = () => { if (PAGE && Array.isArray(PAGE.lanes)) LANES_TEXT = PAGE.lanes.length === LANES ? "all" : PAGE.lanes.join(","); };
    function setPage(page) {
      PAGE = page || null;
      ROWS = rowsOf(PAGE);
      rebuildRowBySeq();
      lanesOfPage();
      render();
    }
    function appendPage(page) {
      // A page of other lanes is a new table, never more rows of this one.
      if (!PAGE || !page || page.warp !== PAGE.warp ||
          String(page.lanes) !== String(PAGE.lanes)) return setPage(page);
      const more = rowsOf(page), before = ROWS, beforeTypes = TYPES;
      ROWS = ROWS.concat(more);              // typed again below: a reader here types a write before
      rebuildRowBySeq();
      PAGE = Object.assign({}, PAGE, { count: ROWS.length, offset: PAGE.offset });
      if (!appendInPlace(before, beforeTypes, more)) render();
    }
    // What a record's row shows of its type (recHtml, sameOf, tagHtml): two entries with one key paint one row.
    const typeKey = (t) => (t ? [t.ty, t.half || "", t.mate ? t.mate.seq : "", t.guess ? 1 : 0, t.ptr ? 1 : 0,
      t.by ? 1 : 0, t.ctype || ""].join("|") : "");
    /** More records under the records on screen, without rebuilding the table: the new rows go under the old ones,
     *  an old row is painted again only when a new record types it again, and the count line and the load-more
     *  button are replaced. The result is the table render() would build. Rebuilding instead parsed, styled and
     *  laid out every loaded row again on each page. False when the body on screen is not the records view of
     *  `before` (the state view, a find still waiting to repaint, a note a full paint would keep, no DOM). */
    function appendInPlace(before, beforeTypes, added) {
      if (STATE || FETCH_ERR || !DOC || !hostEl.querySelector || !PAINTED_SUBS) return false;
      const body = hostEl.querySelector(".st-body"), tbody = hostEl.querySelector(".st-tab tbody");
      if (!body || !tbody || typeof tbody.insertAdjacentHTML !== "function" || !body.firstElementChild) return false;
      const c = bodyContext();
      if (c.q !== PAINTED_Q) return false;
      const oldShown = before.filter((r) => matches(r, c.q)), oldPainted = oldShown.slice(0, MAX_ROWS);
      if (tbody.children.length !== oldPainted.length) return false;
      TYPES = typesOf(ROWS, metaOf, dtypeOf); TYPES_OF = ROWS;
      // a new record that pairs with an old one folds it: the rows on screen are no longer the old ones
      const still = before.filter((r) => matches(r, c.q));
      if (still.length !== oldShown.length || still.some((r, i) => r !== oldShown[i])) return false;
      const shown = oldShown.concat(added.filter((r) => matches(r, c.q))), painted = shown.slice(0, MAX_ROWS);
      const rc = { lanes: c.lanes, reg: c.reg, q: c.q, subOf: c.subOf, at: null, cols: c.cols };
      // An old row is painted again when its type changed, or when the host's sub-expression answer for its pc
      // changed its "k/n" mark or its source cells: the host's SASS listing (or the function it shows) may have changed
      // since the paint.
      const was = PAINTED_SUBS;
      const face = (sub, pc) => { const x = srcHtml(sub, false); return ofHtml(sub, pc) + (x ? x.src + x.where : ""); };
      const subChanged = (r) => {
        const m = rowByIdx.get(r.row) || {}, now = c.subOf(m.pc, m.sass), then = was.has(m.pc) ? was.get(m.pc) : null;
        return now !== then && face(now, m.pc) !== face(then, m.pc);
      };
      // fetchPage cleared FETCH_ERR before this page arrived, and a full paint drops its note, so it goes here too.
      const err = hostEl.querySelector(".st-fetch-err");
      if (err) err.remove();
      oldPainted.forEach((r, i) => {
        if (typeKey(beforeTypes.get(r.seq)) !== typeKey(TYPES.get(r.seq)) || subChanged(r))
          tbody.children[i].outerHTML = recHtml(r, rc);
        // A row clicked or arrowed to took tabindex -1 to hold the focus; a full paint builds it without one.
        else if (tbody.children[i].hasAttribute("tabindex")) tbody.children[i].removeAttribute("tabindex");
      });
      tbody.insertAdjacentHTML("beforeend", painted.slice(oldPainted.length).map((r) => recHtml(r, rc)).join(""));
      indexTbody(tbody);
      PAINTED_SUBS = c.subs;
      // New rows can widen the lane columns. Chromium then repaints the sticky header cells only in part and leaves
      // seams between them until something repaints the header, so the header row (one cell per lane) is built again.
      const thead = hostEl.querySelector(".st-tab thead");
      if (thead) thead.innerHTML = thHtml(c.lanes, false, c.cols);
      body.firstElementChild.outerHTML = recordsNote(shown, painted, c);
      const last = body.lastElementChild;
      if (last && last.querySelector && last.querySelector(".st-more")) last.remove();
      const more = moreNote();
      if (more) body.insertAdjacentHTML("beforeend", more);
      busyInPlace();
      wireMore();
      if (EDGES) EDGES.update();
      const wrap = hostEl.querySelector(".st-wrap");
      if (wrap) stickLater(wrap);
      return true;
    }
    /** The controls a download disables, set in place to what render() would paint for BUSY. False without a DOM. */
    function busyInPlace() {
      const fetchBtn = hostEl.querySelector ? hostEl.querySelector(".st-fetch") : null;
      if (!fetchBtn || typeof fetchBtn.setAttribute !== "function") return false;
      fetchBtn.disabled = BUSY;
      KElapsed.show(fetchBtn, BUSY ? "loading…" : "show lanes", BUSY, busyStartedAt);
      const moreBtn = hostEl.querySelector(".st-more");
      if (moreBtn) moreBtn.disabled = BUSY;
      return true;
    }
    // The host's noFetch words came after this paint (its page became a preview when its status said so): a press
    // sends nothing, drops an unsent lanes edit and a lanes error, and repaints in place, so the greyed controls show
    // the words and the page's own warp and lanes.
    function fetchStopped() {
      if (!noFetch()) return false;
      lanesOfPage();
      FETCH_ERR = null;
      keepScroll(render);
      return true;
    }
    async function fetchPage(q) {
      if (typeof opts.onFetch !== "function" || fetchStopped()) return;
      // A request made while a page loads waits for it, and only the newest such request runs. Dropping it
      // instead would lose a warp picked during the load, and the select would fall back to the old warp.
      if (BUSY) { PENDING = q; return; }
      const g = CAPTURES.now();
      busyStartedAt = performance.now(); BUSY = true; INFLIGHT = q;
      // More of the same rows changes only the buttons while it loads; another warp or lane set shows its select.
      if (!(q.append && !STATE && busyInPlace())) render();
      let page = null;
      try { page = await opts.onFetch(q); } catch (e) { page = { error: String((e && e.message) || e) }; }
      if (!g.live()) return;             // a newer capture owns the table now
      BUSY = false; INFLIGHT = null;
      const next = PENDING;
      PENDING = null;
      if (next) return fetchPage(next);  // the reader asked for something newer while this page loaded
      // A reply for a capture no longer shown changes nothing but the buttons the download disabled.
      if (page?.discarded) { busyInPlace(); return; }
      if (page && page.records) {
        FETCH_ERR = null;
        if (q.append) appendPage(page); else setPage(page);
      } else {
        FETCH_ERR = page && page.error ? "download failed: " + page.error : "download failed: no page";
        render();
      }
    }
    function warpsOf() { return (DOC && DOC.traces) || []; }
    // A stopped crash-mode capture (docs/SASS_TRACE.md §9): per warp the last row that wrote and the one after.
    function stoppedHtml(stop) {
      if (!stop) return "";
      const hex = v => "0x" + Number(v).toString(16);
      const how = stop.trigger === "error"
        ? `the kernel faulted: ${(String(stop.error || "").match(/CUDA_ERROR_[A-Z_]+/) || [stop.error || "error"])[0]}`
        : `the kernel ran past its ${stop.timeout_s != null ? stop.timeout_s + " s " : ""}watchdog`;
      const body = (w) => {
        const last = w.last;
        const ahead = (last && last.ahead) || [];
        // Rows that record nothing follow the last record: the warp stopped in one of them.
        const tail = ahead.length > 1
          ? ` — no record up to <code title="${esc(ahead.map(a => hex(a.pc) + " " + a.sass).join("\n"))}">${hex(ahead[ahead.length - 1].pc)}</code>: it stopped in one of those ${ahead.length} rows`
          : "";
        const sus = (last && last.suspects) || [];
        // the error names no warp, so this warp's access is the fault only if it faulted; the
        // words are the server's headline's (sasstrace_ops.stopped_headline)
        const fault = stop.trigger === "error" && sus.length
          ? ", then the fault if this warp faulted" +
            (sus.length === 1 ? ": " : `, in one of ${sus.length} accesses: `) +
            sus.slice(0, 2).map(a => `<code>${hex(a.pc)} ${esc(a.sass)}</code>`).join(", ")
          : "";
        const where = last
          ? `last wrote at <code>${hex(last.pc)} ${esc(last.sass)}</code>` +
            (fault || (last.next ? `, next <code>${hex(last.next.pc)} ${esc(last.next.sass)}</code>` : "") + tail)
          : "no record";
        return `<b>${esc(String(w.state).replace("_", " "))}</b>, ${where}`;
      };
      // Warps that stopped alike are one line.
      const groups = [];
      for (const w of stop.warps || []) {
        const b = body(w), g = groups.find(x => x.b === b);
        if (g) g.warps.push(w.warp); else groups.push({ b, warps: [w.warp] });
      }
      const name = (ws) => {
        if (ws.length === 1) return "warp " + ws[0];
        const run = ws.every((w, i) => i === 0 || w === ws[i - 1] + 1);
        return "warps " + (run ? ws[0] + "–" + ws[ws.length - 1] : ws.join(", "));
      };
      const rows = groups.slice(0, 8).map(g => `<div class="st-stop-row">${esc(name(g.warps))}: ${g.b}</div>`);
      return `<div class="st-note st-warn st-stopped">⊘ <b>${esc(how)}</b>; each warp's trace ends where it stopped.` +
             rows.join("") + `</div>`;
    }
    // The host passes `lost` with keep_all only for a capture it just made, and drops it (dropOffer) when the press
    // would capture something else.
    const keepAll = () => !!(DOC && OPTS.lost && OPTS.lost.keep_all && opts.onRecapture);
    // a capture whose warps kept their first records and dropped later ones, on a page whose options offer the setting
    // that changes it (a cpu-only or view-only serve hides it)
    const laterStep = () => {
      if (!(DOC && DOC.ring && DOC.ring.keep === "first" && !noFetch() && warpsOf().some((t) => t.lost > 0))) return false;
      // a widget rendered without a page (the Node tests) has no window, so no options to open
      const W = typeof window !== "undefined" ? window : {}, K = W.KSettings;
      const spec = K && K.spec && K.spec("sasstrace.keep");
      return !!(spec && K.visible && K.visible(spec) && W.OutputPane && W.OutputPane.openOptions);
    };
    function metaLine() {
      if (typeof SeededBanner !== "undefined") { if (DOC && DOC.seeded) SeededBanner.note(DOC.seeded, "sasstrace"); else SeededBanner.retract("sasstrace"); }
      if (!DOC) return "";
      const s = DOC.summary || {};
      const w = DOC.warps || {};
      // The stop's verdict lives in the stop note: only the counts here, so the headline is said once (T15).
      const h = String(s.headline || ""), cut = h.lastIndexOf(" \u2014 ");
      // the chip is a pill, set off by a space: the host may hide it when the line above says the same
      const chip = typeof SeededChip !== "undefined"
        ? SeededChip.provHtml({ seeded: DOC.seeded, created_at: DOC.stored_at }) : "";
      // a wrapped ring is a fact with a fix, right after the count it lost: the same capture with room for every record
      const all = keepAll() ? group(OPTS.lost.of) : "";
      const again = all ? ` <button type="button" class="st-keepall" title="Capture again with room for all ${all} records">Keep all ${all}</button>` : "";
      const parts = [esc(plainCounts(DOC.stopped && stoppedHtml(DOC.stopped) && cut >= 0 ? h.slice(cut + 3) : h)) + again];
      // the button says how many records a ring must hold, so the ring's own count goes while it shows
      const kib = (n) => (typeof fmtBytes === "function" ? fmtBytes(n) : n + " B");
      // an address map keeps no ring (§3e)
      if (DOC.ring && !all && !DOC.addrmap) parts.push(`each warp keeps up to ${esc(group(DOC.ring.kept_per_warp ?? DOC.ring.slots))} ` +
        `records (${esc(kib(DOC.ring.bytes))})`);
      // Kept the first records with no Keep all offer (every record would pass what a capture holds): the way to a
      // later step, in the options' own words, with the button that opens them
      if (!all && laterStep()) parts.push(`for a later step, keep the newest records or record fewer rows ` +
        `<button type="button" class="st-later" title="Open the options: When a warp's records are full, Rows recorded">` +
        `Change what it records…</button>`);
      // a set of warps (warps {blocks, in_block}) names its warps, since they are not one run
      // a set by SM's ids hold null for a ring no block took
      const ids = (w.ids || []).filter(i => i != null).sort((a, b) => a - b);
      if (w.ids) parts.push(ids.length ? `warps ${esc(ids.slice(0, 12).join(", "))}${ids.length > 12 ? ` and ${ids.length - 12} more` : ""}` : "no warp");
      else if (w.count != null) parts.push(w.count === 1 ? `warp ${esc(w.first)}` : `warps ${esc(w.first)}–${esc(w.first + w.count - 1)}`);
      if (DOC.registers && DOC.registers.regcount)
        parts.push(`uses ${esc(DOC.registers.regcount.declared)} registers (was ${esc(DOC.registers.regcount.base)})`);
      // the host's "measured from look" tag (lookTag's markup) for a saved state's trace
      return notesChip() + (chip ? chip + " " : "") + (OPTS.look ? String(OPTS.look).trim() + " " : "") +
        (OPTS.staleChip ? OPTS.staleChip + " " : "") +
        parts.filter(Boolean).join(" · ");
    }
    // The build notes: a chip first on the records line, the notes in its popover rather than in a line of their
    // own. EIATTR_SW_WAR is a measured-harmless engine fact on every Blackwell build: kept in the document,
    // dropped here. The page's outside press closes it (outputpane_traces.js, details.wave-chip).
    function notesChip() {
      const warns = DOC ? (DOC.warnings || []).filter(w => !/^EIATTR_\w*SW_WAR is set\b/.test(String(w))).slice(0, 8) : [];
      if (!warns.length) return "";
      return `<details class="wave-chip st-notes"><summary>${warns.length} build note${warns.length === 1 ? "" : "s"}` +
        `</summary><div class="wave-chip-pop">${warns.map(w => `<div class="st-note">${esc(w)}</div>`).join("")}` +
        `</div></details> `;
    }
    // The host's subject moved on: the line stays, without its offer to capture again.
    function dropOffer() {
      if (disposed || !OPTS.lost) return;
      OPTS = Object.assign({}, OPTS, { lost: null });
      if (metaEl) metaEl.innerHTML = metaLine();
    }
    // Find and pin touch only the body, so the find box keeps its caret.
    // An address map's table (docs/SASS_TRACE.md §3e): a row for each buffer and access, reads and writes apart,
    // with its unique bytes, its merged ranges and the first few of them; then what the map could not follow.
    const MAP_RANGES_SHOWN = 4;
    function mapHtml(am) {
      const sides = [...(am.buffers || []), Object.assign({ name: "shared" }, am.shared || {})];
      const rows = sides.flatMap(b => ["read", "write"].map(side => {
        const s = b[side] || { bytes: 0, ranges_total: 0, ranges: [] };
        const shown = (s.ranges || []).slice(0, MAP_RANGES_SHOWN).map(([lo, hi]) => `[${lo}, ${hi})`).join(", ");
        const more = s.ranges_total <= MAP_RANGES_SHOWN ? ""
          : /* not a wait: an abbreviated value or static text. */ ", …" + ` ${group(s.ranges_total - MAP_RANGES_SHOWN)} more`;
        return `<tr><td>${esc(b.name || "?")}</td><td>${side}</td><td class="st-num">${esc(group(s.bytes))}` +
          `${b.bytes ? ` of ${esc(group(b.bytes))}` : ""}</td><td class="st-num">${esc(group(s.ranges_total))}</td>` +
          `<td class="st-map-ranges">${esc(shown + more)}</td></tr>`;
      })).join("");
      const notes = [];
      const w = am.warps || {};
      notes.push(`every warp of the grid: ${group(w.entered)} of ${group(w.of)} entered`);
      if (+am.k > 1) notes.push(`a buffer's ranges are exact to ${am.k} bytes`);
      const lst = am.list || {};
      if (lst.count) notes.push(`${group(lst.count)} access${lst.count === 1 ? "" : "es"} in no buffer, the first ${group(lst.kept)} listed`);
      const tma = am.tma || {};
      if (tma.count) notes.push(`${group(tma.expanded)} of ${group(tma.count)} TMA copies expanded`);
      const unmapped = Object.keys((am.rows || {}).unmapped || {}).length;
      if (unmapped) notes.push(`${group(unmapped)} memory row${unmapped === 1 ? "" : "s"} not mapped (in the export)`);
      return `<div class="st-map"><div class="st-ctl"><b>Addresses read and written</b>` +
        `<button type="button" class="st-map-export" title="Each buffer's unique bytes and merged ranges, reads and writes apart." data-tip="help">Export map CSV</button></div>` +
        `<table class="st-map-table"><thead><tr><th>buffer</th><th>access</th><th>unique bytes</th><th>ranges</th>` +
        `<th>first ranges (offsets)</th></tr></thead><tbody>${rows}</tbody></table>` +
        `<div class="st-note">${esc(notes.join(" · "))}</div></div>`;
    }
    function render() {
      if (disposed) return;
      ensureCss();
      clearTimeout(bodyTimer);
      if (metaEl) metaEl.innerHTML = metaLine();
      if (!DOC) {
        // The host knows what can fill the tab; the widget only says what a SASS trace is.
        const own = typeof opts.emptyHtml === "function" ? opts.emptyHtml() : null;
        hostEl.innerHTML = `<div class="st-note st-empty">` + (own ||
          `No SASS trace yet. <b>Capture a SASS trace</b> to inspect register writes.`) + `</div>`;
        return;
      }
      // typed at each full paint (not the "loading…" one): the host's listing may land after the records
      if (!BUSY || TYPES_OF !== ROWS) { TYPES = typesOf(ROWS, metaOf, dtypeOf); TYPES_OF = ROWS; }
      const warps = warpsOf();
      // While a page loads, the select shows the warp being loaded, so a request built from it during the load
      // (a lanes edit, say) asks for that warp and not the one still on screen.
      const cur = BUSY && INFLIGHT && INFLIGHT.warp != null ? INFLIGHT.warp : (PAGE ? PAGE.warp : null);
      const head = [];
      if (OPTS.stale && !OPTS.staleChip) head.push(`<div class="st-note st-warn">&#9888; ${esc(OPTS.stale)}</div>`);
      // the host's way forward from the failure the stale note names (its own trusted markup, asked at each paint)
      const offer = typeof OPTS.offerHtml === "function" ? OPTS.offerHtml() : "";
      if (offer) head.push(offer);
      if (OPTS.error) head.push(`<div class="st-note st-warn">&#9888; ${esc(OPTS.error)}</div>`);
      if (FETCH_ERR) head.push(`<div class="st-note st-warn st-fetch-err">&#9888; ${esc(FETCH_ERR)}</div>`);
      const stop = stoppedHtml(DOC.stopped);
      if (stop) head.push(stop);
      const untraced = untracedLine(DOC.untraced);
      if (untraced) head.push(`<div class="st-note st-warn st-untraced">&#9888; ${esc(untraced)}</div>`);
      if (!metaEl) head.push(notesChip());
      if (DOC.addrmap) {
        // an address map has no warp's records to page: its table is the capture (docs/SASS_TRACE.md §3e)
        hostEl.innerHTML = head.join("") + mapHtml(DOC.addrmap);
        const b = hostEl.querySelector(".st-map-export");
        if (b) b.onclick = () => downloadMap(b);
        return;
      }
      // With the host's noFetch words, the greyed warp and lanes are tied to them, so a tip or a screen reader says
      // why nothing loads rather than how to load
      const why = noFetch(), whyId = UID + "-nofetch", off = why ? ` disabled aria-describedby="${whyId}"` : "";
      PAINTED_WHY = why;
      const lanesTip = why || "Lanes: all, 0-7 or 0,5,31. Enter loads stored values.";
      const ctl = `<div class="st-ctl">
        <label>warp <select class="st-warp" aria-label="traced warp"${off}>${warps.map(t =>
          `<option value="${esc(t.warp)}"${t.warp === cur ? " selected" : ""}>${esc(t.warp)}${t.seen ? "" : " (not seen)"} · ${esc(group(t.records))} record${t.records === 1 ? "" : "s"}${t.lost ? ", " + esc(group(t.lost)) + " lost" : ""}</option>`).join("")}</select></label>
        <label>lanes <input class="st-lanes" value="${esc(LANES_TEXT)}" placeholder="all, 0-7 or 0,5,31" title="${esc(lanesTip)}" data-tip="help" aria-label="lanes"${off}></label>
        ${why ? `<span class="st-nofetch" id="${whyId}">${esc(why)}</span>` : `<button type="button" class="st-fetch" data-wait-label="loading" title="Load stored lanes; no GPU run." data-tip="help"${BUSY ? " disabled" : ""}>${BUSY ? KElapsed.wait("loading…", busyStartedAt) : "show lanes"}</button>`}
        <label title="auto: each value in the type its writing opcode gives it, else the type the next row that reads it uses, else its source expression's C++ type; the type shows after the register (? = a guess), integers in decimal or hex. raw hex: the bits. Hover a value to see it in every type." data-tip="help" data-setting="trace.intFormat">format <select class="st-fmt" data-setting="sasstrace.format" aria-label="value format">${FORMATS.map(([v, l]) =>
          `<option value="${v}"${v === fmtChoice() ? " selected" : ""}>${l}</option>`).join("")}</select></label>
        <label title="How a 64-bit value in a register pair shows: one value on the low register's record, or each register's 32-bit half on its own record. A 128-bit load always shows its four 32-bit words.${FMT === "auto" ? "" : " A raw format shows every register's 32-bit word."}" data-tip="help">64-bit <select class="st-wide" data-setting="sasstrace.wide" aria-label="how 64-bit values show"${FMT === "auto" ? "" : " disabled"}>` +
          `<option value="64"${WIDE64 ? " selected" : ""}>one value</option><option value="32"${WIDE64 ? "" : " selected"}>two 32-bit halves</option></select></label>
        <button type="button" class="st-state" aria-pressed="${STATE}" title="Every register's value at the pinned record: its last write at or before it, and the sub-expression that wrote it" data-tip="help">state</button>
        ${jumpButtonHtml()}
        ${typeof opts.subexpr === "function" ? `<label title="The file:line and source columns" data-tip="help"><input type="checkbox" class="st-showsrc"${HIDE.has("where") || HIDE.has("src") ? "" : " checked"}> show source</label>` : ""}
        <label>find <input class="st-search" value="${esc(SEARCH)}" placeholder="opcode, R5, row 12" aria-label="filter records" title="Filter by opcode, register reads/writes (R5), or row 12." data-tip="help"></label>
        <button type="button" class="st-export" data-fmt="json" title="Only the shown records and lanes" data-tip="help">export JSON</button>
        <button type="button" class="st-export" data-fmt="csv" title="Export shown records and lanes." data-tip="help">export CSV</button>
        ${hiddenChips()}
      </div>`;
      hostEl.innerHTML = head.join("") + ctl + `<div class="st-body">${bodyHtml()}</div>`;
      wire();
    }
    // A record's lane k (lane number l) as the format shows it: auto by its type (typesOf), a pair's low record the
    // 64-bit value, a predicate's lane its bit of the ballot word (docs/SASS_TRACE.md §3); else one word format.
    function valText(r, k, l, t) {
      // an address record's lane value is that lane's whole address (rowsOf folds in its high word)
      if (r.addr && Array.isArray(r.addr.lanes)) return String(r.addr.lanes[k] ?? "?");
      const w = Array.isArray(r.lanes) ? r.lanes[k] : 0;
      if (FMT !== "auto") return fmtValue(w, FMT);
      if (!t) return fmtValue(w, "hex");
      const hex = INTF === "hex";
      if (t.ty === "pred") return (w >>> l) & 1 ? "T" : "F";
      if (folds(t)) return wideText(w, t.mate.lanes[k], t.ty, hex);
      if (t.ty === "f64") return fmtValue(w, "hex");
      if (WIDE.has(t.ty)) return intText(w, t.ty[0] + "32", hex);
      return /^(f32|f16x2|bf16x2)$/.test(t.ty) ? fmtValue(w, t.ty) : intText(w, t.ty, hex);
    }
    function valTip(r, k, l, t) {
      if (r.addr && Array.isArray(r.addr.lanes))
        return `lane ${l}: ${r.addr.space ? r.addr.space + " " : ""}address ${r.addr.lanes[k] ?? "?"} (${r.addr.operand || ""})`;
      const w = Array.isArray(r.lanes) ? r.lanes[k] : 0;
      // a pair's hover holds its 64-bit value from either half
      const lo = t && t.half === "lo", hi = t && t.half === "hi" && Array.isArray(t.mate.lanes);
      const pair = FMT === "auto" && (lo || hi)
        ? `${destName(lo ? r : t.mate)}:${destName(lo ? t.mate : r)} ${t.ty} ` +
          `${lo ? wideText(w, t.mate.lanes[k], t.ty, false) : wideText(t.mate.lanes[k], w, t.ty, false)}  ` : "";
      return pair + tipOf(w);
    }
    // "u": a uniform register, one value by construction; "eq": the stored lanes happen to hold one value (a word, a
    // pair or a predicate bit); null: per lane. A stored lane that did not execute keeps its dimmed cell.
    function sameOf(r, lanes, t) {
      if (!Array.isArray(r.lanes) || r.kind === "note" || r.kind === "UP") return null;
      let key = null, n = 0;
      for (let k = 0; k < lanes.length; k++) {
        const l = lanes[k], w = r.lanes[k] >>> 0;
        if (!((r.stored >>> l) & 1)) continue;
        if (!((r.mask >>> l) & 1)) return null;
        const v = r.addr && Array.isArray(r.addr.lanes) ? String(r.addr.lanes[k])   // the whole address, not its low word
          : FMT !== "auto" || !t ? w : t.ty === "pred" ? (w >>> l) & 1
          : folds(t) ? w + ":" + (t.mate.lanes[k] >>> 0) : w;
        if (n++ && v !== key) return null;
        key = v;
      }
      return r.kind === "UR" ? (n ? "u" : null) : n > 1 ? "eq" : null;
    }
    function tagHtml(r, t) {
      if (FMT !== "auto" || !t || t.ty === "pred") return "";
      // The tip says what the tag means, never what the type was read from; a plain type gets none.
      let face = t.half === "alone" && t.ty !== "f64" ? t.ty[0] + "32" : t.ty, tip = "";
      if ((t.half === "lo" || t.half === "hi") && !joined(t)) {
        const lo = t.half === "lo";
        face = t.half;
        tip = `the ${lo ? "low" : "high"} 32 bits of the ${t.ty} ${destName(lo ? r : t.mate)}:${destName(lo ? t.mate : r)}` +
          (t.quad ? ", from a 128-bit load, which always shows its four 32-bit words" : "");
      }
      else if (t.guess) { face += "?"; tip = t.by ? "a guessed type" : "a guessed type, shown as an integer"; }
      else if (t.ptr && !t.by && !t.ctype) tip = "probably a pointer parameter";
      const more = [tip];
      if (folds(t)) more.push(`the 64-bit ${destName(r)}:${destName(t.mate)}`);
      if (t.half === "alone") more.push("half of a 64-bit pair whose other half is not on the next record");
      tip = more.filter(Boolean).join(" · ");
      return `<span class="st-ty${t.guess ? " st-guess" : ""}"${tip ? ` title="${esc(tip)}"` : ""}>${esc(face)}</span>`;
    }
    // "2/8": the row is one of the SASS rows of its sub-expression (an unrolled loop, a repeat), listed in the hover.
    function ofHtml(sub, pc) {
      if (!sub || !(sub.n > 1) || !Array.isArray(sub.rows)) return "";
      const lo = Math.max(0, Math.min(sub.k - 6, sub.n - 12));
      const list = sub.rows.slice(lo, lo + 12).map((x) => (x.pc === pc ? "▸ " : "   ") + "0x" +
        Number(x.pc).toString(16) + "  " + (x.sass || ""));
      const tip = `one of ${sub.n} SASS rows of ${sub.text || "this sub-expression"}: this row may not hold its final value\n` +
        (lo ? /* not a wait: an abbreviated value or static text. */ "   …\n" : "") + list.join("\n") + (lo + 12 < sub.n ? /* not a wait: an abbreviated value or static text. */ "\n   …" : "");
      return `<span class="st-of" title="${esc(tip)}">${sub.k}/${sub.n}</span>`;
    }
    // The source and file:line cells, when the host joins rows to the source (subexpr): the row's sub-expression, else
    // its source line, quieter. In the register state the code is a link that shows it in the source.
    function srcHtml(sub, link) {
      if (typeof opts.subexpr !== "function") return null;
      const s = (sub && sub.src) || null, code = sub && sub.text ? sub.text : s ? s.code : "";
      const face = !code ? "" : link
        ? `<a class="st-sub st-clip" href="#" tabindex="-1" title="Show ${esc(code)} in the source">${esc(code)}</a>`
        : `<span class="st-clip" data-tip="cut" title="${esc(code)}">${esc(code)}</span>`;
      return { src: `<td class="st-src${sub && sub.text ? "" : " st-line"}">${face}</td>`,
               where: `<td class="st-where">` +
                 (s ? `<span class="st-clip" data-tip="cut" title="${esc(s.where)}"><bdi>${esc(s.where)}</bdi></span>` : "") + `</td>` };
    }
    /** One record as a table row; c = {lanes, reg, q, subOf, at}: `at` set paints a register-state row. */
    function recHtml(r, c) {
      const lanes = c.lanes, state = c.at != null;
      const m = rowByIdx.get(r.row) || {};
      // an address record shows each lane's whole address, so its low word's type says nothing
      const t = r.addr ? null : c.typeOf ? c.typeOf(r) : TYPES.get(r.seq);
      const same = sameOf(r, lanes, t);
      let cells;
      if (r.kind === "note" || r.kind === "UP") {
        cells = `<td class="st-note-cell" colspan="${lanes.length || 1}">${esc((m.slots || []).map(s => s.note).filter(Boolean)[0] || "value not captured")}</td>`;
      } else if (r.kind === "map") {
        // a TMA row's map: its words are the map's, so the row shows what they decode to
        cells = `<td class="st-note-cell st-tma" colspan="${lanes.length || 1}" title="${esc(tmaTip(r.tma))}">${esc(tmaText(r.tma))}</td>`;
      } else if (same) {
        const k = lanes.findIndex((l) => (r.stored >>> l) & 1), n = lanes.filter((l) => (r.stored >>> l) & 1).length;
        const why = same === "u" ? "a uniform register: one value for the whole warp"
          : `all ${n} ${lanes.length < LANES ? "shown " : ""}lanes hold this value`;
        cells = `<td class="st-same" colspan="${lanes.length}" title="${esc(why + "\n" + valTip(r, k, lanes[k], t))}">` +
          `<span class="st-sv"><span class="st-mk st-mk-${same}">${same === "u" ? "U" : "="}</span><span class="st-v">${esc(valText(r, k, lanes[k], t))}</span></span></td>`;
      } else {
        const texts = lanes.map((l, k) => (r.stored >>> l) & 1 ? valText(r, k, l, t) : null);
        const head = sharedHead(texts.filter((x) => x != null)), k0 = texts.findIndex((x) => x != null);
        const face = (k) => !head ? esc(texts[k]) : `<span class="st-pre${k === k0 ? "" : " st-cut"}">` +
          `${esc(texts[k].slice(0, head))}</span>${esc(texts[k].slice(head))}`;
        cells = lanes.map((l, k) => {
          const stored = (r.stored >>> l) & 1, exec = (r.mask >>> l) & 1;
          if (!stored) return `<td class="st-none" title="lane ${l} was not active at this row" data-tip="row">—</td>`;
          const from = r.older && r.older.get(k);
          const cls = (exec ? "" : " st-off") + (from ? " st-old" : "");
          const tip = (from ? `lane ${l} was not active at #${r.seq}: its value from #${from.seq} (row ${rowNo(from.row)})\n` : "") +
            (exec ? "" : `lane ${l} did not execute this row (its guard was false); the register kept `) + valTip(r, k, l, t);
          return `<td${cls ? ` class="${cls.trim()}"` : ""} title="${esc(tip)}">${face(k)}</td>`;
        }).join("");
      }
      const pcAttr = m.pc != null ? ` data-pc="${esc(m.pc)}"` : "";
      const sassText = m.sass || (r.kind === "note" ? "" : "?");
      const dn = destName(r), reg = c.reg;
      const fold = folds(t) ? destName(t.mate) : "";
      const writes = reg && (dn.toLowerCase() === c.q || fold.toLowerCase() === c.q);
      const sub = c.subOf(m.pc, m.sass);
      const sassCell = reg ? esc(sassText).replace(new RegExp(reg.source, "gi"), '$1<mark class="st-reg">$2</mark>') : esc(sassText);
      const atWait = r.kind === "AR"
        ? `<span class="st-at" title="${esc((m.slots || []).filter(s => s.kind === "AR" && s.reg === r.reg).map(s => s.note)[0] || "the value as of this row's wait")}">@wait</span>`
        : r.addr ? `<span class="st-at" title="${esc(`each lane's ${r.addr.space || ""} address ${r.addr.operand || ""}` +
            (r.addr.access ? ` (${r.addr.access})` : "") + ", as the row read it, before it ran")}">address</span>`
        : /^in/.test(String(r.kind)) || r.kind === "map" ? `<span class="st-at" title="what the row read, before it ran">read</span>` : "";
      const destCell = (REG_ONLY_RE.test(dn)
        ? `<button type="button" class="st-follow" tabindex="-1" data-reg="${esc(dn)}" title="Follow ${esc(dn)}: the records that write or read it (F on a focused record)">${esc(dn)}</button>` : esc(dn)) +
        (fold ? `<span class="st-dim">:</span><button type="button" class="st-follow st-dim" tabindex="-1" data-reg="${esc(fold)}" title="Follow ${esc(fold)}, the high half of this 64-bit value">${esc(fold)}</button>` : "") +
        atWait + tagHtml(r, t);
      // the point's own write: a folded row's point is its high record
      const cls = state ? "st-srow" + (r.seq === c.at || (fold && t.mate.seq === c.at) ? " st-now" : "")
        : "st-rec" + (PIN && PIN.seq === r.seq ? " st-pin" : "") + (ACT === r.seq ? " st-act" : "") +
          (LIT_PC != null && m.pc === LIT_PC ? " st-lit" : "") + (reg ? (writes ? " st-w" : " st-r") : "");
      let src = null;
      const srcCells = () => src || (src = srcHtml(sub, state) || {});
      const at = { n: () => `<td>${r.seq}</td>`, row: () => `<td>${rowNo(r.row)}${ofHtml(sub, m.pc)}</td>`,
        sass: () => `<td class="st-sass" data-tip="cut" title="${esc(sassText + (state ? `  (row ${rowNo(r.row)}, record #${r.seq})` : ""))}">${sassCell}</td>`,
        dest: () => `<td class="st-dest">${destCell}</td>`,
        src: () => srcCells().src || "", where: () => srcCells().where || "",
        // a map record's stored bits are the map's words, and every lane that ran the row wrote them all
        act: () => r.kind === "map"
          ? `<td title="executed lanes mask 0x${(r.mask >>> 0).toString(16)} · map words stored 0x${(r.stored >>> 0).toString(16)}">${popcount(r.mask)}/${popcount(r.mask)}</td>`
          : `<td title="executed lanes mask 0x${(r.mask >>> 0).toString(16)} · stored 0x${(r.stored >>> 0).toString(16)}">${popcount(r.mask)}/${popcount(r.stored)}</td>` };
      return `<tr${state ? "" : ` id="${UID}-r${r.seq}"`} class="${cls}" data-seq="${r.seq}" data-row="${r.row}"${pcAttr}>` +
        (c.cols || colsShown()).map(([k]) => at[k]()).join("") + cells + `</tr>`;
    }
    // The record the register state is taken at: the pinned one, else the keyboard's, else the last loaded.
    function statePoint() {
      // a 64-bit value's row is both its records, so its state is taken after the high one
      const past = (seq) => { const t = TYPES.get(seq); return folds(t) ? t.mate.seq : seq; };
      if (PIN && ROWS.some((r) => r.seq === PIN.seq)) return past(PIN.seq);
      if (ACT != null && ROWS.some((r) => r.seq === ACT)) return past(ACT);
      return ROWS.length ? ROWS[ROWS.length - 1].seq : null;
    }
    /** PURE over ROWS: each register at record `seq` (an AR record is its R), R, P, UR, UP: its last write, and per
     *  shown lane the last record that stored that lane. A lane that was not active at the last write keeps its
     *  earlier value: the row is then a merged record whose `older` maps those lanes to the record they come from. */
    function stateAt(seq) {
      const last = new Map(), lanes = PAGE && Array.isArray(PAGE.lanes) ? PAGE.lanes : [];
      let notes = 0;
      // a read record holds its register's word: the state shows that word, not the address the row read through it
      const word = (r) => (r.addr || r.addrHalf ? Object.assign({}, r, { addr: undefined, addrHalf: false }) : r);
      for (const x of ROWS) {
        if (x.seq > seq) continue;
        if (x.kind === "note") { notes++; continue; }
        const r = word(x), d = r.kind === "AR" ? "R" + r.reg : destName(r), e = last.get(d) || { from: [] };
        e.r = r;
        lanes.forEach((l, k) => { if ((r.stored >>> l) & 1) e.from[k] = r; });
        last.set(d, e);
      }
      const view = (e) => {
        const older = new Map();
        lanes.forEach((l, k) => { if (e.from[k] && e.from[k] !== e.r) older.set(k, e.from[k]); });
        if (!older.size || !Array.isArray(e.r.lanes)) return e.r;
        const bit = (l) => (1 << l) >>> 0;
        return Object.assign({}, e.r, { older,
          lanes: lanes.map((l, k) => (e.from[k] ? e.from[k].lanes[k] : 0)),
          stored: lanes.reduce((m, l, k) => (e.from[k] ? (m | bit(l)) >>> 0 : m), 0),
          mask: lanes.reduce((m, l, k) => (e.from[k] && ((e.from[k].mask >>> l) & 1) ? (m | bit(l)) >>> 0 : m), 0) });
      };
      const rank = { R: 0, P: 1, UR: 2, UP: 3 };
      const key = (d) => { const x = /^([A-Z]+)(\d+)$/.exec(d) || [0, d, 0]; return [rank[x[1]] ?? 9, +x[2]]; };
      const regs = [...last.keys()].sort((a, b) => { const p = key(a), q = key(b); return p[0] - q[0] || p[1] - q[1]; });
      const shown = new Map(regs.map((d) => [d, view(last.get(d))]));
      // a pair reads as 64 bits only while both halves are still the pair's own write
      const typeOf = (r) => {
        const t = TYPES.get(r.seq);
        if (!t || (t.half !== "lo" && t.half !== "hi")) return t;
        const other = shown.get((r.kind === "UR" ? "UR" : "R") + (t.half === "lo" ? r.reg + 1 : r.reg - 1));
        return other === t.mate && !r.older ? t : Object.assign({}, t, { half: "alone" });
      };
      return { regs: [...shown.values()], notes, typeOf };
    }
    function thHtml(lanes, state, cols = colsShown()) {
      const tips = {
        where: "the source file and line of this row",
        src: "the sub-expression this row computes, or its source line (grey) when it has none of its own",
        n: state ? "the record that last wrote the register" : "record number, in the order the warp executed",
        row: "the SASS row, numbered as in the SASS pane; 2/8 = one of 8 rows of its sub-expression",
        sass: state ? "the SASS row that last wrote or read the register" : "the SASS instruction",
        dest: "the register this record wrote and its type; click one to follow it",
        act: "lanes that executed / lanes that stored a value" };
      const cls = { where: "st-where", src: "st-src", sass: "st-sass", dest: "st-dest" };
      const rsz = (k) => `<span class="st-rsz" data-col="${k}" title="drag to resize; double-click for the natural width"></span>`;
      return `<tr>` + cols.map(([k]) => `<th${cls[k] ? ` class="${cls[k]}"` : ""} data-col="${k}" title="${esc(tips[k])}">` +
          `<button type="button" class="st-hide" tabindex="-1" data-col="${k}" title="${esc(tips[k])}. Click to hide this column">` +
          `${esc(colName(k, state))}</button>${rsz(k)}</th>`).join("")
        + `${lanes.map(l => `<th class="st-lane" title="lane ${l}; —: not active at that row">${l}${rsz("lane")}</th>`).join("")}</tr>`;
    }
    /** What a body paint reads once: the shown lanes, the find text and its register, the sub-expression join. */
    function bodyContext() {
      const lanes = PAGE && Array.isArray(PAGE.lanes) ? PAGE.lanes : [];
      const q = SEARCH.trim().toLowerCase();
      const subs = new Map();
      const subOf = (pc, sass) => {
        if (pc == null || typeof opts.subexpr !== "function") return null;
        if (!subs.has(pc)) { let s = null; try { s = opts.subexpr(pc, sass); } catch (e) { s = null; } subs.set(pc, s); }
        return subs.get(pc);
      };
      return { lanes, q, reg: regQuery(q), subOf, subs, cols: colsShown() };
    }
    /** The records view's count line over the table. */
    function recordsNote(shown, painted, c) {
      const notes = [];
      if (PAGE) {
        const total = PAGE.total != null ? PAGE.total : ROWS.length;
        // an address row shows its high word's record too, so both count
        const lows = new Set(ROWS.filter((r) => r.addrHalf).map((r) => r.seq - 1));
        // a 64-bit value's row holds its high half's record too
        for (const r of ROWS) if (folds(TYPES.get(r.seq))) lows.add(r.seq);
        const nShown = shown.length + shown.filter((r) => lows.has(r.seq)).length;
        notes.push(`${group(painted.length + painted.filter((r) => lows.has(r.seq)).length)} of ${group(nShown)} ` +
          `record${nShown === 1 ? "" : "s"} shown` +
          (ROWS.length < total ? ` — ${group(ROWS.length)} of ${group(total)} loaded` : "") +
          (shown.length > MAX_ROWS ? ` — narrow with find` : ""));
        for (const n of PAGE.notes || []) notes.push(esc(n));
        if (c.reg) {
          // a 64-bit value's row writes both its registers
          const w = shown.filter((r) => { const t = TYPES.get(r.seq);
            return destName(r).toLowerCase() === c.q || (folds(t) && destName(t.mate).toLowerCase() === c.q); }).length;
          const rd = shown.filter((r) => c.reg.test(sourcesOf((rowByIdx.get(r.row) || {}).sass))).length;
          notes.push(`<b>${esc(c.q.toUpperCase())}</b>: written by ${w}, read by ${rd} of the loaded records`);
        }
      }
      // How to use the rows is the count's tip, not a line on the face.
      // The headline and the warp picker say how many were lost already, so the count names the loss on hover only.
      const tips = [painted.length ? "Hover a record to light its SASS row, click to pin it (or ↑↓ and Enter), click a register to follow it" : "",
        PAGE && PAGE.lost ? (PAGE.keep === "first"
          ? `The warp wrote ${group(PAGE.written)} records; it kept the first and dropped the ${group(PAGE.lost)} after them (more records per warp keep them)`
          : `The warp wrote ${group(PAGE.written)} records; the oldest ${group(PAGE.lost)} were overwritten (more records per warp keep them)`) : ""];
      const tip = tips.filter(Boolean).join("\n");
      const hint = tip ? ` title="${esc(tip)}" data-tip="help"` : "";
      return `<div class="st-note"${hint}>${notes.join(" · ")}</div>`;
    }
    /** A chip per hidden column, which shows it again: last in the bar, so a new one moves nothing before it. */
    function hiddenChips() {
      const cols = COLS.filter(([k]) => HIDE.has(k) && hasCol(k));
      return cols.length ? `<span class="st-hidden">` + cols.map(([k]) =>
        `<button type="button" class="st-unhide" data-col="${k}" title="Show the ${esc(colName(k, STATE))} column again">+ ${esc(colName(k, STATE))}</button>`).join("") + `</span>` : "";
    }
    /** The load-more line under the records, or "" when every record is loaded. */
    function moreNote() {
      const why = noFetch();
      const more = PAGE && PAGE.total != null && ROWS.length < PAGE.total
        ? `<button type="button" class="st-more"${BUSY || why ? " disabled" : ""}${why ? ` title="${esc(why)}" aria-describedby="${UID}-nofetch"` : ""}>load ${Math.min(PAGE_LIMIT, PAGE.total - ROWS.length)} more</button>` : "";
      return more ? `<div class="st-note">${more}</div>` : "";
    }
    /** Notes, the record table (or the register state) and the load-more button. */
    function bodyHtml() {
      const c = bodyContext(), { lanes, q, reg, subOf } = c;
      PAINTED_Q = q; PAINTED_SUBS = c.subs;
      // The region starts with the sticky offset the last table measured, so a repaint with the same columns needs
      // no restyle of every cell once it is laid out (stickLater).
      const sw = sassWidth();
      const region = (label, trs, state) => `<style class="st-colw">${widthCss()}</style>` +
        `<div class="st-wrap" tabindex="0" role="region" aria-label="${label}"` +
        (L0 ? ` style="--st-l0: ${L0};"` : "") + `>` +
        `<table class="st-tab" id="${UID}-t"${sw ? ` style="--st-sassw: ${sw};"` : ""}><thead>${thHtml(lanes, state, c.cols)}</thead>` +
        `<tbody>${trs}</tbody></table></div>`;
      if (STATE) {
        const at = statePoint();
        if (at == null) return `<div class="st-note">No record loaded.</div>`;
        const { regs, notes, typeOf } = stateAt(at);
        const shown = regs.filter((r) => matches(r, q, typeOf(r))).slice(0, MAX_ROWS);
        const r0 = ROWS.find((r) => r.seq === at), m0 = rowByIdx.get(r0.row) || {};
        const warn = [];
        if (PAGE && PAGE.lost) warn.push(PAGE.keep === "first"
          ? `<span class="st-warn" title="The warp kept its first records only: what it wrote after the last kept record is not listed">&#9888; ${group(PAGE.lost)} later records dropped</span>`
          : `<span class="st-warn" title="The ring kept the newest records only: a register last written before record #${ROWS[0].seq} is not listed">&#9888; ${group(PAGE.lost)} older records overwritten</span>`);
        if (notes) warn.push(`<span class="st-warn" title="${notes} rows before this point write registers the trace cannot read (see their notes): a value listed here may be older than what such a row wrote">&#9888; ${notes} uncaptured</span>`);
        // both steps before the text that changes with each step: neither moves under the pointer
        const head = `<button type="button" class="st-step" data-d="-1" title="the record before">&#8249;</button>` +
          `<button type="button" class="st-step" data-d="1" title="the record after">&#8250;</button>` +
          `<span title="Click a record in the records view to move this point. Values are for the lanes shown, from the records loaded so far. A register written only by rows outside the capture's Rows recorded setting is not listed.">registers at <b>#${at}</b> <span class="st-dim">row ${rowNo(r0.row)} ${esc(m0.sass || "")}</span></span>` +
          ` · ${shown.length} register${shown.length === 1 ? "" : "s"}` +
          (warn.length ? " · " + warn.join(" · ") : "");
        const trs = shown.map((r) => recHtml(r, { lanes, reg, q, subOf, at, typeOf, cols: c.cols })).join("");
        return `<div class="st-note st-statehead">${head}</div>` +
          region("Register state: each register's last write at or before the chosen record, one column per lane. " +
                 "Arrow keys pick a register, Enter shows its sub-expression in the source, F follows it", trs, true);
      }
      const shown = ROWS.filter((r) => matches(r, q));
      const painted = shown.slice(0, MAX_ROWS);
      const trs = painted.map((r) => recHtml(r, { lanes, reg, q, subOf, at: null, cols: c.cols })).join("");
      return recordsNote(shown, painted, c) +
        region("SASS trace records: one row per register write, one column per lane. Arrow keys pick a record, Enter pins it, F follows its register", trs, false) +
        moreNote();
    }
    /** Repaint the body only (find); a host without a DOM repaints all. */
    function renderBody() {
      clearTimeout(bodyTimer);
      const body = DOC && hostEl.querySelector ? hostEl.querySelector(".st-body") : null;
      if (!body) return render();
      // the host's noFetch words changed since the last full paint (its page became a preview): the controls above the
      // body must say so too, and load-more's aria-describedby needs their words' element
      if (noFetch() !== PAINTED_WHY) return keepScroll(render);
      body.innerHTML = bodyHtml();
      wireBody();
    }
    function wire() {
      const sel = hostEl.querySelector(".st-warp");
      const lanesIn = hostEl.querySelector(".st-lanes");
      const fetchBtn = hostEl.querySelector(".st-fetch");
      const fmtSel = hostEl.querySelector(".st-fmt");
      const search = hostEl.querySelector(".st-search");
      const go = () => {
        if (fetchStopped()) return;      // before the lanes are read, so a typo leaves no error under the greyed box
        const lanes = parseLanes(lanesIn ? lanesIn.value : LANES_TEXT);
        if (lanes === undefined) {         // never widen a typo to every lane
          FETCH_ERR = "lanes: use 0-7, 0,5,31 or all (0..31)";
          return render();
        }
        fetchPage({ warp: sel ? +sel.value : (PAGE && PAGE.warp), lanes, offset: 0, limit: PAGE_LIMIT, append: false });
      };
      if (sel) sel.onchange = go;
      if (fetchBtn) fetchBtn.onclick = go;
      if (lanesIn) lanesIn.onkeydown = (e) => { if (e.key === "Enter") go(); };
      if (lanesIn) lanesIn.oninput = () => { LANES_TEXT = lanesIn.value; };
      if (fmtSel) fmtSel.onchange = () => {
        const v = fmtSel.value, f = v === "auto-hex" ? "auto" : v;
        const ints = v === "auto-hex" ? "hex" : v === "auto" ? "dec" : null;
        setFormat(f, ints);
        if (typeof opts.onFormat === "function") opts.onFormat(f, ints);
      };
      const stateBtn = hostEl.querySelector(".st-state");
      if (stateBtn) stateBtn.onclick = () => { STATE = !STATE; render(); };
      const wideSel = hostEl.querySelector(".st-wide");
      if (wideSel) wideSel.onchange = () => { setWide(wideSel.value); if (typeof opts.onWide === "function") opts.onWide(wideSel.value); };
      const showSrc = hostEl.querySelector(".st-showsrc");
      if (showSrc) {
        // one of the two hidden: neither on nor off, and a click shows both
        showSrc.indeterminate = HIDE.has("where") !== HIDE.has("src");
        showSrc.onchange = () => { for (const k of ["where", "src"]) showSrc.checked ? HIDE.delete(k) : HIDE.add(k); columnsChanged(); };
      }
      for (const b of hostEl.querySelectorAll ? hostEl.querySelectorAll(".st-unhide") : [])
        b.onclick = () => { HIDE.delete(b.dataset.col); columnsChanged(); };
      const jump = hostEl.querySelector(".st-jumpbtn");
      if (jump) jump.onclick = () => opts.onJump(window.JumpButton.next(JUMP));
      if (search) search.oninput = () => {
        SEARCH = search.value;
        clearTimeout(bodyTimer);
        bodyTimer = setTimeout(renderBody, 150);
      };
      const exports = hostEl.querySelectorAll ? hostEl.querySelectorAll(".st-export") : [];
      for (const b of exports) b.onclick = () => download(b.dataset.fmt, b);
      wireBody();
    }
    // Lanes scroll sideways and say so (Waveform.scrollEdges); each body repaint is a new scroller, so a new frame.
    let EDGES = null, edgeObs = null;
    function laneEdges(wrap) {
      const W = typeof window !== "undefined" ? window.Waveform : null;
      if (!W || !W.scrollEdges || !wrap.parentNode || !wrap.getBoundingClientRect) return;
      if (wrap.parentNode.classList && wrap.parentNode.classList.contains("wv-frame")) {
        if (EDGES) EDGES.update();                    // this scroller has its frame
        return;
      }
      EDGES = W.scrollEdges(wrap, {
        keys: "Shift+End (Shift+Home: lane 0)",
        table: () => wrap.querySelector("table.st-tab"),
        inset: () => {
          // where the lanes start on screen: the source columns before SASS scroll away before it sticks
          const d = wrap.querySelector("th.st-dest") || wrap.querySelector("th.st-sass");
          return d ? Math.max(0, d.getBoundingClientRect().right - wrap.getBoundingClientRect().left) : 0;
        },
      });
      try {
        // A hidden tab measures nothing: the edges update when it shows.
        if (!edgeObs && typeof ResizeObserver === "function")
          edgeObs = new ResizeObserver((es) => { if (EDGES) EDGES.update(); for (const x of es) stickLater(x.target); });
        if (edgeObs) { edgeObs.disconnect(); edgeObs.observe(wrap); }
      } catch (e) { /* no observer: the edges update on scroll */ }
      EDGES.update();
    }
    // A one-value cell keeps its value in view while the lanes scroll: it sticks past the sticky SASS and dest columns.
    // --st-l0 is inherited by every cell, so a new value restyles the whole table: it is written only when it changed.
    function stickLeft(wrap) {
      const d = wrap && wrap.querySelector ? wrap.querySelector("th.st-dest") || wrap.querySelector("th.st-sass") : null;
      if (!wrap || !wrap.style || typeof getComputedStyle !== "function") return;
      if (!d) {            // no sticky column: a one-value cell sticks at the left edge
        L0 = "0px";
        if (wrap.style.getPropertyValue("--st-l0") !== L0) wrap.style.setProperty("--st-l0", L0);
        return;
      }
      const w = d.getBoundingClientRect().width;
      if (!(w > 0)) return;
      const v = (parseFloat(getComputedStyle(d).left) || 0) + w + "px";
      L0 = v;
      if (wrap.style.getPropertyValue("--st-l0") !== v) wrap.style.setProperty("--st-l0", v);
    }
    // The offset matters only once the lanes scroll sideways: unscrolled, a one-value cell starts right of the sticky
    // columns and never sticks. So a new table is painted first, and its offset is measured and set after that paint
    // (or at its first sideways scroll, if that comes sooner), off the path from the reply to the first frame. A
    // scroller already scrolled sideways (a pane resize) waits one frame for its new offset.
    // dispose cancels both waits, so a widget unmounted before they fire is not kept alive by them.
    let l0Wait = 0, l0Timer = 0, l0Wrap = null;
    function stickLater(wrap) {
      if (!wrap || !wrap.addEventListener) return;
      if (typeof requestAnimationFrame !== "function") return stickLeft(wrap);
      l0Wrap = wrap;
      if (!wrap.__st_l0) {
        wrap.__st_l0 = true;
        wrap.addEventListener("scroll", () => { if (l0Wrap === wrap) { l0Wrap = null; stickLeft(wrap); } }, { passive: true });
      }
      if (l0Wait || l0Timer) return;
      l0Wait = requestAnimationFrame(() => {
        l0Wait = 0;
        l0Timer = setTimeout(() => {
          l0Timer = 0;
          const w = l0Wrap;
          l0Wrap = null;
          if (w && !disposed && w.isConnected !== false) stickLeft(w);
        }, 0);
      });
    }
    function stickCancel() {
      if (l0Wait && typeof cancelAnimationFrame === "function") cancelAnimationFrame(l0Wait);
      clearTimeout(l0Timer);
      l0Wait = 0; l0Timer = 0; l0Wrap = null;
    }
    // The state view's ‹ ›: the point moves to the record before or after, as a pin there would.
    function stepPoint(d) {
      // a folded 64-bit value is one step: its row starts at its low record, the one before its high record
      const low = (k) => { const t = ROWS[k] && TYPES.get(ROWS[k].seq); return t && t.half === "hi" && joined(t) ? k - 1 : k; };
      const at = statePoint(), i = ROWS.findIndex((x) => x.seq === at);
      const r = i < 0 ? null : ROWS[low((d < 0 ? low(i) : i) + d)];
      if (!r) return;
      PIN = info(r); ACT = r.seq;
      if (typeof opts.onPick === "function") opts.onPick(PIN);
      renderBody();
    }
    function wireMore() {
      const moreBtn = hostEl.querySelector(".st-more");
      // The lanes box may hold an unsent edit: a page of other lanes would mislabel these rows.
      if (moreBtn) moreBtn.onclick = () => fetchPage({ warp: PAGE.warp, lanes: PAGE.lanes,
        offset: PAGE.offset + ROWS.length, limit: PAGE_LIMIT, append: true });
    }
    function wireBody() {
      wireMore();
      const tbody = hostEl.querySelector(".st-tab tbody");
      indexTbody(tbody);
      if (!tbody) return;
      // A register-state row (st-srow) joins as the record that wrote it.
      const recOf = (el) => {
        const tr = el && el.closest ? el.closest("tr.st-rec, tr.st-srow") : null;
        if (!tr) return null;
        const r = rowBySeq.get(+tr.dataset.seq);
        return r ? info(r) : null;
      };
      // A pin owns the join until unpinned: a hover (also synthesized under a still cursor) never displaces it. The
      // state view is about one pinned point, so there a hover shows where each register was written.
      tbody.onmouseover = (e) => { if (PIN && !STATE) return; const i = recOf(e.target); if (i && typeof opts.onHover === "function") opts.onHover(i); };
      tbody.onmouseleave = () => { if (PIN && !STATE) return; if (typeof opts.onHover === "function") opts.onHover(null); };
      const pin = (i) => {
        PIN = (PIN && PIN.seq === i.seq) ? null : i;
        if (typeof opts.onPick === "function") opts.onPick(PIN);
        // the pin is one class: toggle it in place, never rebuild the table
        if (pinnedTr) { pinnedTr.classList.remove("st-pin"); pinnedTr = null; }
        if (PIN != null) {
          pinnedTr = trBySeq.get(PIN.seq) || null;
          if (pinnedTr) pinnedTr.classList.add("st-pin");
        }
      };
      tbody.onclick = (e) => {
        const f = e.target && e.target.closest ? e.target.closest("button.st-follow") : null;
        if (f) { followReg(f.dataset.reg); return; }
        const a = e.target && e.target.closest ? e.target.closest("a.st-sub") : null;
        if (a) {
          e.preventDefault();
          const i = recOf(a);
          if (i && typeof opts.onSource === "function") opts.onSource(i);
          return;
        }
        if (STATE) return;
        const i = recOf(e.target);
        if (!i) return;
        pin(i);
        // The record clicked is where the keyboard stands too (TIMING-6).
        const tr = e.target.closest("tr.st-rec");
        ACT = +tr.dataset.seq;
        if (actTr && actTr !== tr) actTr.classList.remove("st-act");
        tr.classList.add("st-act");
        actTr = tr;
        tr.tabIndex = -1;
        if (tr.focus) tr.focus({ preventScroll: true });
      };
      // The arrows, Home and End move a real focus onto record rows (tabindex -1) so screen readers follow; Enter or Space pins.
      for (const b of hostEl.querySelectorAll ? hostEl.querySelectorAll(".st-step") : []) b.onclick = () => stepPoint(+b.dataset.d);
      const wrap = hostEl.querySelector(".st-wrap");
      if (!wrap) return;
      laneEdges(wrap);
      stickLater(wrap);
      const light = (tr) => {
        if ((!PIN || STATE) && tr && typeof opts.onHover === "function") { const i = recOf(tr); if (i) opts.onHover(i); }
      };
      // The state view's register rows take the same keys: the arrows move, Enter shows the row's sub-expression.
      const ROW = () => (STATE ? "tr.st-srow" : "tr.st-rec");
      const cursor = () => (STATE ? SACT : ACT);
      const actRow = () => wrap.querySelector(`${ROW()}[data-seq="${cursor()}"]`);   // the body may be repainted
      wrap.onkeydown = (e) => {
        const onRow = e.target && e.target.matches && e.target.matches(ROW());
        // Shift+Tab from a row landed on the region, whose focusin sent it straight back: the region leaves the order for this key.
        if (e.key === "Tab" && onRow && e.shiftKey && !e.altKey && !e.ctrlKey && !e.metaKey) {
          const prev = stopBefore(wrap);
          if (prev) { e.preventDefault(); prev.focus(); }
          return;
        }
        if ((e.target !== wrap && !onRow) || e.altKey || e.ctrlKey || e.metaKey) return;
        if ((e.key === "Home" || e.key === "End") && e.shiftKey) {
          e.preventDefault();
          wrap.scrollLeft = e.key === "End" ? wrap.scrollWidth : 0;
          return;
        }
        // Row buttons are not tab stops: a hundred of them buried the controls after the table.
        if ((e.key === "f" || e.key === "F") && onRow) {
          const fb = e.target.querySelector("button.st-follow");
          if (fb) { e.preventDefault(); followReg(fb.dataset.reg); }
          return;
        }
        const trs = [...tbody.querySelectorAll(ROW())];
        if (!trs.length) return;
        const k = trs.findIndex((tr) => +tr.dataset.seq === cursor());
        if (e.key === "Enter" || e.key === " ") {
          if (k < 0) return;
          e.preventDefault();
          const i = recOf(trs[k]);
          if (i && STATE) { if (typeof opts.onSource === "function") opts.onSource(i); }
          else if (i) pin(i);
          return;
        }
        const last = trs.length - 1;
        const to = e.key === "ArrowDown" ? (k < 0 ? 0 : Math.min(last, k + 1))
          : e.key === "ArrowUp" ? (k < 0 ? 0 : Math.max(0, k - 1))
          : e.key === "Home" ? 0 : e.key === "End" ? last : null;
        if (to == null) return;
        e.preventDefault();
        const tr = trs[to];
        if (STATE) SACT = +tr.dataset.seq; else ACT = +tr.dataset.seq;
        if (STATE) {
          for (const t of trs) t.classList.toggle("st-act", t === tr);
        } else {
          if (actTr && actTr !== tr) actTr.classList.remove("st-act");
          tr.classList.add("st-act");
          actTr = tr;
        }
        tr.tabIndex = -1;
        tr.focus({ preventScroll: true });
        if (tr.scrollIntoView) tr.scrollIntoView({ block: "nearest" });
        light(tr);
      };
      // Focus returning restores the active record; leaving drops the keyboard's light. Wired once per region.
      const on = (ev, fn) => { if (wrap.addEventListener && !wrap["__st_" + ev]) { wrap["__st_" + ev] = true; wrap.addEventListener(ev, fn); } };
      on("focusin", (e) => {
        const tr = cursor() != null ? actRow() : null;
        if (!tr) return;
        if (e.target === wrap) { tr.tabIndex = -1; tr.focus({ preventScroll: true }); }
        light(tr);
      });
      on("focusout", (e) => {
        if (e.relatedTarget && wrap.contains(e.relatedTarget)) return;
        if ((!PIN || STATE) && cursor() != null && typeof opts.onHover === "function") opts.onHover(null);
      });
    }
    // json: one object per record; csv: one row per record and one column per lane, as the current format renders.
    function exportText(fmt) {
      const lanes = PAGE && Array.isArray(PAGE.lanes) ? PAGE.lanes : [];
      // page.py _dest / _wait_note, the agent's form.
      const dest = (r) => r.kind === "AR" ? "R" + r.reg + "@wait" : destName(r);
      const arNote = (r, m) => r.kind === "AR"
        ? (m.slots || []).filter(s => s.kind === "AR" && s.reg === r.reg).map(s => s.note)[0] : undefined;
      const q = SEARCH.trim().toLowerCase();
      // the rows the table shows, each folded 64-bit row with its high record after it: the exports carry every
      // record of what is shown
      const shown = ROWS.filter((r) => matches(r, q)).slice(0, MAX_ROWS).flatMap((r) => { const t = TYPES.get(r.seq);
        return folds(t) ? [r, t.mate] : [r]; });
      const meta = (r) => rowByIdx.get(r.row) || {};
      if (fmt === "csv") {
        const cell = (t) => /[",\n]/.test(t) ? '"' + t.replace(/"/g, '""') + '"' : t;
        // note, last, only when an AR record is shown; tma after it, only when a TMA row's map record is (§3d)
        const withNote = shown.some((r) => r.kind === "AR"), withTma = shown.some((r) => r.kind === "map");
        const head = ["seq", "row", "pc", "sass", "dest", "mask", "stored", ...lanes.map((l) => "lane" + l),
                      ...(withNote ? ["note"] : []), ...(withTma ? ["tma"] : [])];
        const lines = [head.join(",")];
        for (const r of shown) {
          const m = meta(r), t = TYPES.get(r.seq);
          // a map record's lanes hold the map's words, which its tma cell decodes: no lane values
          const vals = lanes.map((l, k) => r.kind !== "map" && ((r.stored >>> l) & 1) ? valText(r, k, l, t) : "");
          lines.push([r.seq, r.row, m.pc != null ? m.pc : "", cell(m.sass || ""), dest(r),
                      "0x" + (r.mask >>> 0).toString(16), "0x" + (r.stored >>> 0).toString(16), ...vals,
                      ...(withNote ? [cell(arNote(r, m) || "")] : []),
                      ...(withTma ? [r.kind === "map" ? cell(tmaTip(r.tma).replace(/\n/g, "; ")) : ""] : [])].join(","));
        }
        return lines.join("\n") + "\n";
      }
      const out = {
        schema: "kernelscope/sasstrace_export@1", kernel: DOC && DOC.kernel, warp: PAGE ? PAGE.warp : null,
        lanes, format: FMT, records: shown.map((r) => {
          const m = meta(r), o = {};
          lanes.forEach((l, k) => { if ((r.stored >>> l) & 1) o[l] = r.lanes[k] >>> 0; });
          const rec = { seq: r.seq, row: r.row, pc: m.pc != null ? m.pc : null, sass: m.sass || "",
                        dest: dest(r), mask: r.mask >>> 0, stored: r.stored >>> 0, lanes: o };
          const note = arNote(r, m);
          if (note) rec.note = note;
          if (r.addr && Array.isArray(r.addr.lanes)) {
            // each lane's whole address, as page.py's rows form carries it (§3b, §7)
            const a = {};
            lanes.forEach((l, k) => { if (r.addr.lanes[k] != null) a[l] = r.addr.lanes[k]; });
            rec.addr = { space: r.addr.space || null, operand: r.addr.operand || null,
                         ...(r.addr.access ? { access: r.addr.access } : {}), lanes: a };
          }
          if (r.kind === "map") {
            delete rec.lanes;                         // the map's words, decoded in tma
            rec.tma = r.tma || null;
          }
          return rec;
        }) };
      return JSON.stringify(out, null, 1) + "\n";
    }
    function download(fmt, btn) {
      save(exportText(fmt), `${(DOC && DOC.kernel) || "sasstrace"}_w${PAGE ? PAGE.warp : 0}.${fmt}`, btn);
    }
    function save(text, name, btn) {
      try {
        const blob = new Blob([text], { type: /\.csv$/.test(name) ? "text/csv" : "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove();
        setTimeout(() => URL.revokeObjectURL(url), 2000);
        flash(btn, "saved", "saved " + name);
      } catch (e) { flash(btn, "failed", "export failed: " + ((e && e.message) || e)); }
    }
    // The map's CSV is the serve's (sass_trace_get export "map", addrmap.to_csv), the text the CLI writes too.
    async function downloadMap(btn) {
      if (typeof opts.onFetch !== "function") return;
      let got = null;
      try { got = await opts.onFetch({ export: "map" }); } catch (e) { got = { error: String((e && e.message) || e) }; }
      if (got && got.ok && typeof got.csv === "string") save(got.csv, `${(DOC && DOC.kernel) || "sasstrace"}.addrmap.csv`, btn);
      else if (!(got && got.discarded)) flash(btn, "failed", "export failed: " + ((got && got.error) || "no reply"));
    }
    // The result shows on the button at its own width (the next button never moves under the pointer), the file
    // name in its tip; a second press inside the flash keeps the real label to come back to.
    // A hovered button's title sits in data-kstip while the tip layer holds it (tooltips.js): read and write it there,
    // or the layer's hide would drop the help text and keep the flash's.
    const btnTip = (b) => (b.hasAttribute("data-kstip") ? b.getAttribute("data-kstip") : b.title || "");
    const setBtnTip = (b, t) => { if (b.hasAttribute("data-kstip")) b.setAttribute("data-kstip", t); else b.title = t; };
    function flash(btn, word, tip) {
      if (!btn) return;
      if (btn.dataset.stLabel == null) {
        btn.dataset.stLabel = btn.textContent; btn.dataset.stTip = btnTip(btn);
        btn.style.minWidth = btn.getBoundingClientRect().width + "px";
      }
      btn.textContent = word; setBtnTip(btn, tip);
      btn.classList.toggle("st-copied", word === "saved");
      clearTimeout(btn._stFlash);
      btn._stFlash = setTimeout(() => {
        btn.textContent = btn.dataset.stLabel; setBtnTip(btn, btn.dataset.stTip);
        btn.style.minWidth = ""; btn.classList.remove("st-copied");
        delete btn.dataset.stLabel; delete btn.dataset.stTip;
      }, 1600);
    }
    // The reverse join: a repaint of the rows only; a pin stays.
    function setFocusPc(pc) {
      const v = pc == null ? null : +pc;
      if (v === LIT_PC) return;
      LIT_PC = v;
      for (const tr of litTrs) tr.classList.remove("st-lit");
      litTrs = [];
      if (LIT_PC == null) return;
      for (const tr of (trsByPc.get(LIT_PC) || [])) {
        tr.classList.add("st-lit");
        litTrs.push(tr);
      }
    }
    render();
    return { setData, setStale, setPage, appendPage, render, dropOffer, setFormat, setJump, setWide, setColumns, setSearch, followReg, exportText, setFocusPc,
             dispose() { disposed = true; CAPTURES.cancel(); clearTimeout(bodyTimer); edgeObs?.disconnect();
               EDGES?.dispose(); stickCancel(); DOC = null; PAGE = null; ROWS = []; rowBySeq.clear();
               trBySeq = new Map(); trsByPc = new Map(); pinnedTr = null; actTr = null; litTrs = [];
               TYPES = new Map(); PAINTED_SUBS = null; },
             state: () => ({ DOC, PAGE, ROWS, FMT, INTF, SEARCH, PIN, LIT_PC, TYPES, STATE, JUMP, WIDE64,
                             hidden: [...HIDE], widths: Object.assign({}, WIDTHS) }) };
  }

  const api = { create, untracedLine, plainCounts, decodeColumns, rowsOf, parseLanes, fmtValue, autoFormat, destName, tipOf, sourcesOf,
                opType, readType, typesOf, cType, intText, wideText, sharedHead, tmaText, tmaTip, MAX_ROWS, PAGE_LIMIT };
  if (typeof window !== "undefined") window.SassTrace = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})();
