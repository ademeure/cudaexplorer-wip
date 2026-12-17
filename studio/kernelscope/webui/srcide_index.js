// Copyright (c) 2026 Aroun Demeure
"use strict";
// window.KSrcIdeIndex: pure CUDA C++ source scanner and blob Web Worker dispatcher
// (ZERO DOM; loaded before srcide.js and directly in Node).
(function () {
  function buildIndexModule() {

  const ID_CH = /[A-Za-z0-9_]/;
  const DIMS = /^(?:threadIdx|blockIdx|blockDim|gridDim)$/;
  // The language's own words would light up on every line and hide the real matches.
  const KEYWORDS = new Set(("auto bool break case catch char class const constexpr continue default delete do "
    + "double else enum explicit extern false float for friend goto if inline int long namespace new "
    + "noexcept nullptr operator private protected public register return short signed sizeof static "
    + "struct switch template this throw true try typedef typename union unsigned using virtual void "
    + "volatile while size_t uint8_t uint16_t uint32_t uint64_t int8_t int16_t int32_t int64_t "
    + "__global__ __device__ __host__ __shared__ __constant__ __restrict__ __forceinline__ __noinline__ "
    + "asm volatile define include pragma ifdef ifndef endif else elif undef").split(/\s+/));

  // CUDA-aware: threadIdx.x is one symbol, so the cursor on either half returns the compound.
  function wordAt(text, off) {
    text = String(text || "");
    if (off == null || off < 0 || off > text.length) return null;
    let s = off, e = off;
    if (!(s < text.length && ID_CH.test(text[s])) && s > 0 && ID_CH.test(text[s - 1])) { s--; e = s; }
    if (!(s < text.length && ID_CH.test(text[s]))) return null;
    while (s > 0 && ID_CH.test(text[s - 1])) s--;
    while (e < text.length && ID_CH.test(text[e])) e++;
    let word = text.slice(s, e);
    if (/^\d/.test(word)) return null;                  // a number
    if (DIMS.test(word) && text[e] === "." && /[xyzw]/.test(text[e + 1] || "")
        && !ID_CH.test(text[e + 2] || "")) { e += 2; word = text.slice(s, e); }
    else if (/^[xyzw]$/.test(word) && text[s - 1] === ".") {
      let b = s - 1;
      while (b > 0 && ID_CH.test(text[b - 1])) b--;
      if (DIMS.test(text.slice(b, s - 1))) { s = b; word = text.slice(s, e); }
    }
    return { start: s, end: e, word };
  }
  const isKeyword = (w) => KEYWORDS.has(w);

  // Whole-word; a compound matches only itself, and plain threadIdx never matches inside threadIdx.x.
  function occurrences(text, symbol, limit) {
    text = String(text || ""); symbol = String(symbol || "");
    const out = [];
    if (!symbol) return out;
    limit = limit || 2000;
    const dim = DIMS.test(symbol);
    let i = 0;
    while ((i = text.indexOf(symbol, i)) >= 0) {
      const e = i + symbol.length;
      const okL = i === 0 || !ID_CH.test(text[i - 1]);
      let okR = e >= text.length || !ID_CH.test(text[e]);
      if (okR && dim && text[e] === "." && /[xyzw]/.test(text[e + 1] || "")
          && !ID_CH.test(text[e + 2] || "")) okR = false;
      if (okL && okR) { out.push({ start: i, end: e }); if (out.length >= limit) break; }
      i = e;
    }
    return out;
  }

  // One line, not blank, at most 200 chars; a selection that is exactly one word matches whole words only.
  function selectionMatches(text, sel, limit) {
    sel = String(sel || "");
    if (!sel || sel.length > 200 || /\n/.test(sel) || !sel.trim()) return [];
    if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(sel)) return occurrences(text, sel, limit);
    const out = []; let i = 0;
    limit = limit || 2000;
    while ((i = text.indexOf(sel, i)) >= 0) {
      out.push({ start: i, end: i + sel.length });
      if (out.length >= limit) break;
      i += sel.length;
    }
    return out;
  }

  // Offsets and line breaks are kept, so the outline scanner sees code only and every line keeps its number. Read as
  // the compiler reads them: a // comment or a string continued by a backslash at the end of the line, a raw string
  // R"x(...)x" over lines, and a digit separator (1'000), which starts no character literal. comments: an array that
  // collects each comment's {start, end, block} offsets.
  function blankNonCode(text, comments) {
    const out = text.split("");
    const n = text.length;
    const blank = (a, b) => { for (let k = a; k < b; k++) if (text[k] !== "\n" && text[k] !== "\r") out[k] = " "; };
    const digitSep = (k) => {
      if (!/[0-9A-Fa-f]/.test(text[k - 1] || "") || !/[0-9A-Fa-f]/.test(text[k + 1] || "")) return false;
      let h = k - 1;
      while (h > 0 && /[\w'.]/.test(text[h - 1])) h--;
      return /[0-9]/.test(text[h]) || (text[h] === "." && /[0-9]/.test(text[h + 1] || ""));
    };
    // past any backslash-newline at k: the compiler joins those lines before it reads a token
    const splice = (k) => {
      for (;;) {
        if (text[k] !== "\\") return k;
        if (text[k + 1] === "\n") k += 2;
        else if (text[k + 1] === "\r" && text[k + 2] === "\n") k += 3;
        else return k;
      }
    };
    let i = 0;
    while (i < n) {
      const c = text[i], d = text[i + 1], s = i;
      if (c === "/" && d === "/") {
        for (;;) {
          while (i < n && text[i] !== "\n") i++;
          const p = text[i - 1] === "\r" ? i - 2 : i - 1;
          if (i < n && p > s + 1 && text[p] === "\\") { i++; continue; }
          break;
        }
        blank(s, i);
        if (comments) comments.push({ start: s, end: i, block: false });
      } else if (c === "/" && d === "*") {
        const e = text.indexOf("*/", i + 2);
        i = e < 0 ? n : e + 2;
        blank(s, i);
        if (comments) comments.push({ start: s, end: i, block: true });
      } else if (c === '"' && /(?:^|\W)(?:u8|[uUL])?R$/.test(text.slice(Math.max(0, i - 4), i))) {
        const open = text.indexOf("(", i + 1), delim = open < 0 ? null : text.slice(i + 1, open);
        if (delim == null || delim.length > 16 || /[\s\\)"]/.test(delim)) { i++; continue; }
        const close = text.indexOf(")" + delim + '"', open + 1);
        i = close < 0 ? n : close + delim.length + 2;
        blank(s, i);
      } else if (c === '"' || (c === "'" && !digitSep(i))) {
        // Line splicing comes before escapes, as in the compiler: "a\\<newline>n}" is one string holding \n}.
        i++;
        for (;;) {
          i = splice(i);
          if (i >= n || text[i] === c || text[i] === "\n") break;
          i = text[i] === "\\" ? splice(i + 1) + 1 : i + 1;
        }
        if (i < n && text[i] === c) i++;
        blank(s, Math.min(i, n));
      } else i++;
    }
    return out.join("");
  }
  // code with every preprocessor directive blanked, its backslash-continued lines too; offsets and line breaks kept.
  // A directive starts where code (comments and strings blanked) has a # first on its line, and goes on while the raw
  // text's line ends in a backslash: the compiler splices lines first, inside a string or a comment too, and code has
  // lost those backslashes.
  function noDirectives(code, text) {
    if (text == null) text = code;
    const out = code.split(""), re = /^[ \t]*#/gm, n = code.length;
    let m;
    while ((m = re.exec(code))) {
      let i = m.index, e;
      for (;;) {
        e = text.indexOf("\n", i);
        if (e < 0) e = n;
        for (let k = i; k < e; k++) out[k] = " ";
        i = e + 1;
        const cont = text[e - 1] === "\\" || (text[e - 1] === "\r" && text[e - 2] === "\\");
        if (e >= n || !cont) break;
      }
      re.lastIndex = Math.min(i, n);
      if (i >= n) break;
    }
    return out.join("");
  }
  // Built once per text: a scan from 0 per symbol was O(symbols x length).
  function lineIndex(text) {
    const starts = [0];
    for (let i = 0; i < text.length; i++) if (text.charCodeAt(i) === 10) starts.push(i + 1);
    return (off) => {
      let lo = 0, hi = starts.length - 1;
      while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (starts[mid] <= off) lo = mid; else hi = mid - 1; }
      return lo + 1;
    };
  }
  const CTRL_WORDS = /^(?:if|for|while|switch|return|else|sizeof|catch|__sass__|alignof|decltype|defined|static_assert|constexpr|operator|noexcept|__launch_bounds__|__attribute__|__cluster_dims__)$/;
  const HEAD_STOP = /^(?:if|else|for|while|switch|return|new|throw|do|case|sizeof|co_return|co_await)$/;

  // [{name, kind, line, endLine, detail, at, open, close}]; a function is name(...) followed by {, with a type-like
  // token in front. at: the name's offset; open and close: its body's braces, for a symbol with a body.
  function outline(text) { return outlineScan(text).syms; }
  // The outline with the texts it read, which the declarations scan reads again: code (comments and strings blanked),
  // braces (code with its preprocessor lines blanked too), lineOf, closeBrace (the } closing a {) and declHead (a
  // declaration's head, back to the last ; { or }).
  function outlineScan(text) {
    text = String(text || "");
    const code = blankNonCode(text);
    const lineOf = lineIndex(code);
    const syms = [];
    const n = code.length;
    // A directive's braces (a #define holding "{") are not the code's.
    const braces = noDirectives(code, text);
    const closeBrace = (from) => {           // from = index of '{'
      let depth = 0;
      for (let i = from; i < n; i++) {
        if (braces[i] === "{") depth++;
        else if (braces[i] === "}") { depth--; if (depth === 0) return i; }
      }
      return n - 1;
    };
    const mre = /^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)/gm;
    let m;
    while ((m = mre.exec(code))) syms.push({ name: m[1], kind: "macro", line: lineOf(m.index), endLine: lineOf(m.index), detail: "#define",
                                             at: m.index + m[0].length - m[1].length });
    const sre = /\b(struct|class|union|namespace)([ \t]+)([A-Za-z_]\w*)(?:[ \t]*(?:final|:[^{;]*))?[ \t\r\n]*\{/g;
    // a body inside a #define is the macro's: no symbol here, and its range would swallow the code after the macro
    while ((m = sre.exec(code))) {
      const ob = code.indexOf("{", m.index + m[0].length - 1);
      if (braces[ob] !== "{") continue;
      const cb = closeBrace(ob);
      syms.push({ name: m[3], kind: m[1] === "namespace" ? "namespace" : "struct",
                  line: lineOf(m.index), endLine: lineOf(cb), detail: m[1],
                  at: m.index + m[1].length + m[2].length, open: ob, close: cb });
    }
    const bre = /\b__sass__[ \t]*\(/g;
    while ((m = bre.exec(code))) {
      const ob = code.indexOf("{", m.index);
      if (ob < 0 || braces[ob] !== "{") continue;
      const cb = closeBrace(ob);
      syms.push({ name: "__sass__ block", kind: "sass", line: lineOf(m.index), endLine: lineOf(cb), detail: "inline SASS" });
    }
    const structNames = new Set(syms.filter(x => x.kind === "struct").map(x => x.name));
    // A declaration's head: back from its name to the last ; { or } of the code. Its words come without its
    // preprocessor lines (noDirectives' extent, continued lines read from the raw text), which belong to no declaration
    // wherever they sit: a #define holding __global__ makes no kernel, and an #if between the type and the name hides
    // nothing. d: the end of its last preprocessor line, before which a macro call with no ; may stand.
    const declHead = (at) => {
      let h = at;
      while (h > 0 && !/[;{}]/.test(braces[h - 1])) h--;
      let d = 0;
      for (let k = at - 1; k >= h; k--) if (code[k] !== braces[k]) { d = k + 1 - h; break; }
      return { h, d, bare: braces.slice(h, at) };
    };
    // the declaration's first line (a template<...> or a return type above the name), where SASS may map too: its
    // first token after the head's last preprocessor line
    const headLineOf = (hd, line) => {
      const k0 = hd.bare.slice(hd.d).search(/\S/);
      return k0 < 0 ? line : lineOf(hd.h + hd.d + k0);
    };
    const ore =/\boperator[ \t]*(\(\)|\[\]|[^\s\w(]+)[ \t]*\(/g;
    while ((m = ore.exec(code))) {
      let i = m.index + m[0].length, depth = 1;
      while (i < n && depth > 0) { if (code[i] === "(") depth++; else if (code[i] === ")") depth--; i++; }
      if (depth !== 0) continue;
      const rest = code.slice(i, i + 200);
      const after = /^(?:[ \t\r\n]*(?:const|noexcept(?:[ \t]*\([^)]*\))?|override|final|volatile|&&?))*[ \t\r\n]*\{/.exec(rest);
      if (!after) continue;
      const ob = i + after[0].length - 1;
      if (braces[ob] !== "{") continue;                   // inside a #define: no operator of this file's code
      const line = lineOf(m.index), cb = closeBrace(ob);
      syms.push({ name: "operator" + m[1], kind: "function", line, endLine: lineOf(cb), detail: "operator",
                  headLine: headLineOf(declHead(m.index), line), at: m.index, open: ob, close: cb });
    }
    // A constructor's member initialisers (": a(1), b{2}") end where the body's brace starts: -1 when none does.
    const initListEnd = (k) => {
      const stop = Math.min(n, k + 4000);
      const ws = () => { while (k < stop && /\s/.test(code[k])) k++; };
      for (;;) {
        ws();
        const nm = /^[A-Za-z_][\w:]*(?:<[^;{}()]*>)?/.exec(code.slice(k, k + 200));
        if (!nm) return -1;
        k += nm[0].length; ws();
        const o = code[k], cl = o === "(" ? ")" : o === "{" ? "}" : null;
        if (!cl) return -1;
        let depth = 0;
        for (; k < stop; k++) { if (code[k] === o) depth++; else if (code[k] === cl && --depth === 0) break; }
        if (k >= stop) return -1;
        k++; ws();
        if (code[k] === ",") { k++; continue; }
        return code[k] === "{" ? k : -1;
      }
    };
    // An explicit specialisation names its arguments before the parameters: idle<int>(...).
    const fre = /([A-Za-z_]\w*)(?:[ \t]*<(?:[^<>;{}()]|<[^<>;{}()]*>)*>)?[ \t]*\(/g;
    while ((m = fre.exec(code))) {
      const name = m[1];
      if (CTRL_WORDS.test(name)) continue;
      let i = m.index + m[0].length, depth = 1;
      while (i < n && depth > 0) { if (code[i] === "(") depth++; else if (code[i] === ")") depth--; i++; }
      if (depth !== 0) continue;
      const rest = code.slice(i, i + 200);
      // Qualifiers may repeat; a constructor's initializer list sits between them and the brace.
      const quals = /^(?:[ \t\r\n]*(?:const|noexcept(?:[ \t]*\([^)]*\))?|override|final|volatile|&&?|\[\[[^\]]*\]\]|__attribute__[ \t]*\(\((?:[^()]|\([^()]*\))*\)\)|->[ \t]*[\w<>,* \t&]+(?:::[\w<>,* \t&]+)*))*[ \t\r\n]*/.exec(rest);
      let ob = i + quals[0].length;
      const init = code[ob] === ":" && code[ob + 1] !== ":";
      if (init) ob = initListEnd(ob + 1);
      // a body inside a #define is the macro's, so it is no function here and its range would swallow the next one
      if (ob < 0 || code[ob] !== "{" || braces[ob] !== "{") continue;
      const hd = declHead(m.index);
      // one level of parentheses inside: __launch_bounds__((CONSUMERS + 1) * 32, 1) left "* 32, 1)" behind, and the
      // kernel dropped out of the outline and every fold that reads it
      const head = hd.bare
        .replace(/__launch_bounds__\s*\((?:[^()]|\([^()]*\))*\)|__attribute__\s*\(\((?:[^()]|\([^()]*\))*\)\)|\[\[[^\]]*\]\]|template\s*<[^>]*>/g, " ");
      const headWords = head.replace(/[*&]/g, " ").trim().split(/\s+/).filter(Boolean);
      // Nothing in front: a call or a macro, unless it is a constructor.
      if (!headWords.length && !init && !structNames.has(name)) continue;
      const last = headWords.length ? headWords[headWords.length - 1] : name;
      if (!/^[A-Za-z_][\w:<>,]*$/.test(last) && !/>$/.test(last)) continue;
      if (HEAD_STOP.test(last)) continue;
      const cb = closeBrace(ob);
      // The head holds no preprocessor line (declHead): a #define holding __global__ makes no kernel of the function
      // after it, and a kernel's declaration (the kernel lens's line) starts at its first token, so a template<...>,
      // __launch_bounds__ or extern "C" line keeps the lens above it.
      const kernel = /\b__global__\b/.test(hd.bare);
      const detail = head.replace(/\s+/g, " ").trim();
      const sym = { name, kind: kernel ? "kernel" : "function", line: lineOf(m.index),
                    endLine: lineOf(cb), detail: detail.length > 60 ? /* not a wait: an abbreviated value or static text. */ "…" + detail.slice(-58) : detail,
                    at: m.index, open: ob, close: cb };
      sym.headLine = headLineOf(hd, sym.line);
      if (kernel) sym.declLine = sym.headLine;
      syms.push(sym);
      fre.lastIndex = ob + 1;                               // skip the parameter list
    }
    syms.sort((a, b) => a.line - b.line || b.endLine - a.endLine);
    return { syms, code, braces, lineOf, closeBrace, declHead };
  }

  // Go to Definition (docs/SOURCE_IDE.md) reads declarations from the text alone, as rename does: no types, and no
  // scopes beyond the enclosing function's parameters and locals. A chunk it cannot tell is a declaration declares
  // nothing, so a lookup falls through to the file's index.
  const QUALIFIERS = /^(?:const|volatile|static|extern|inline|register|constexpr|consteval|constinit|mutable|thread_local|virtual|explicit|__shared__|__constant__|__device__|__host__|__global__|__managed__|__grid_constant__|__restrict__|__restrict|restrict|__forceinline__|__noinline__|__inline__)$/;
  const CV = "const|volatile|__restrict__|__restrict|restrict";     // what may stand between pointer marks
  // words that start a statement which declares nothing, or that never stand in a declaration's type
  const DECL_STOP = /^(?:return|delete|throw|goto|case|else|do|new|co_return|co_await|co_yield|friend|using|typedef|template|operator|sizeof|break|continue|public|private|protected|static_assert)$/;
  // a template head, attributes and launch bounds anywhere; then the labels and access specifiers a statement starts with
  const DECL_NOISE = /template\s*<(?:[^<>]|<(?:[^<>]|<[^<>]*>)*>)*>|\[\[[^\]]*\]\]|__attribute__\s*\(\((?:[^()]|\([^()]*\))*\)\)|\b(?:alignas|__align__|__launch_bounds__|__cluster_dims__|__declspec)\s*\([^()]*\)/g;
  const DECL_LEAD = /^(?:\s*(?:case\b[^;:]*|[A-Za-z_]\w*\s*):(?!:))*/;
  // a type, its template arguments taken out: words joined by spaces or ::, then pointer and reference marks and
  // cv-qualifiers. "i <" and "std::cout <<" are none.
  const TYPE = new RegExp("^\\s*(?:[A-Za-z_]\\w*(?:\\s*::\\s*|\\s+))*[A-Za-z_]\\w*(?:[\\s*&]|\\b(?:" + CV + ")\\b)*$");
  const TAG_BODY = /^(\s*(?:[A-Za-z_]\w*\s+)*?(?:struct|class|union|enum(?:\s+(?:class|struct))?)\b\s*)([A-Za-z_]\w*)?\s*(?:final\s*)?(?::[^{;]*)?\{/;
  const TAG_FORWARD = /^(\s*(?:struct|class|union|enum(?:\s+(?:class|struct))?)\s+)([A-Za-z_]\w*)\s*(?::[\w\s:<>,]*)?$/;
  const ENUM_HEAD = /\benum\b((?:\s+(?:class|struct)\b)?\s*)([A-Za-z_]\w*)?\s*(?::[^;{}]*)?$/;
  const CONTROL = /^\s*(?:else\s+)?(?:for|if|while|switch)\s*(?:constexpr\s*)?\(/;
  // a lambda's head, up to the { of its body, its introducer after an =, a ( or a , (a[2]{ is an array's): its
  // parameter list, when it has one, is group 1
  const LAMBDA = /(?:^|[=(,])\s*\[[^\]]*\]\s*(?:(?:__device__|__host__)\s*)*(?:\(([^()]*)\))?\s*(?:(?:mutable|constexpr|noexcept|__device__|__host__)\s*)*(?:->[^{};()]*)?$/;
  const POINTER_DECLARATOR = new RegExp("^\\(\\s*[*&]+\\s*(?:(?:" + CV + ")\\s+)*([A-Za-z_]\\w*)(?=\\s*\\)\\s*[(\\[])");
  const UNTYPED_HEAD = new RegExp("^[\\s*&]*(?:(?:" + CV + ")[\\s*&]+)*$");
  // where a declarator's initialiser starts: a single = (not ==, <=, += and the like), or a range-for's or a
  // bit-field's colon
  const INIT = /(?<![=!<>+\-*/%&|^])=(?!=)|(?<!:):(?!:)/;
  const spaces = (s) => " ".repeat(s.length);
  // A { after this head opens an initialiser, which its statement goes on past (= {, T x{, a[2]{, f(a, {); else a
  // block or a body, as after ), else, do, try and a lambda's head.
  const initialiser = (head) => /(?:[=,(\]]|\w)\s*$/.test(head) && !/\b(?:else|do|try)\s*$/.test(head) && !LAMBDA.test(head);

  // s with what each bracket holds blanked and the outermost brackets kept, offsets kept: "f(a, g(b)) [i]" reads
  // "f(       ) [ ]", so a comma or an = inside an argument list or an initialiser is not the declaration's.
  function blankNested(s) {
    const out = s.split("");
    let depth = 0;
    for (let i = 0; i < out.length; i++) {
      const c = out[i];
      if (c === "(" || c === "[" || c === "{") { if (depth++) out[i] = " "; }
      else if (c === ")" || c === "]" || c === "}") { if (depth > 0 && --depth) out[i] = " "; }
      else if (depth) out[i] = " ";
    }
    return out.join("");
  }
  // [start, end) of each declarator of a blankNested text: its commas outside a template's <...>. In an
  // initialiser, << and <= are operators, and a < is a template's bracket when a > closes it before the text ends
  // (foo<float, N, 1 << 5>(), whose commas are skipped with it); else it is a comparison (a < b ? a : b, hi). Past
  // the text's last > no < can close, so none is searched for.
  function topCommas(f) {
    const out = [], lastClose = f.lastIndexOf(">");
    let angle = 0, init = false, a = 0;
    for (let i = 0; i < f.length; i++) {
      const c = f[i];
      if (c === "=") init = true;
      else if (c === "<" && init) {
        if (f[i + 1] === "<" || f[i + 1] === "=") { i++; continue; }
        if (i > lastClose) continue;
        for (let k = i + 1, d = 1; k <= lastClose; k++) {
          if (f[k] === "<" && f[k + 1] === "<") k++;
          else if (f[k] === "<") d++;
          else if (f[k] === ">" && --d === 0) { i = k; break; }
        }
      }
      else if (c === "<") angle++;
      else if (c === ">" && angle) angle--;
      else if (c === "," && !angle) { out.push([a, i]); a = i + 1; init = false; }
    }
    out.push([a, f.length]);
    return out;
  }
  // The name one declarator declares, {name, at, call, type, init}, or null: "int *p = 0", "float (*fn)(int)",
  // "a[4]", and "T f(int)" (call: a prototype, or a local's constructor arguments). type: the text in front of the
  // name; init: an initialiser follows (=, {} or a range-for's :). f: the piece blankNested, raw: as written.
  // typed: the piece holds the type too, so a name with no type in front of it (a call, an assignment) declares
  // nothing; else only pointer marks and cv-qualifiers may stand in front.
  function declaratorOf(f, raw, typed) {
    f = f.replace(/\b(?:decltype|__typeof__|typeof)\s*\(\s*\)/g, (m) => m.replace(/[()]/g, " "));   // a type's
    const cut = f.search(INIT);
    let head = cut < 0 ? f : f.slice(0, cut), name, at, call = false, init = cut >= 0;
    const open = head.indexOf("(");
    // (*fn)(int) and (&a)[4], never f(&x, y), a call
    const ptr = open < 0 ? null : POINTER_DECLARATOR.exec(raw.slice(open));
    if (ptr) {
      name = ptr[1]; at = open + ptr[0].length - name.length; head = head.slice(0, open);
    } else {
      if (open >= 0) {
        if (!/^\(\s*\)(?:[\w\s&*:<>,]|->|\(\s*\)|\[\s*\])*$/.test(head.slice(open))) return null;
        head = head.slice(0, open).trimEnd().replace(/<[^<>()]*>$/, "");   // an explicit specialisation's arguments
        call = true;
      } else {                                            // array bounds, a brace initialiser
        head = head.trimEnd();
        for (let o; /[\]}]$/.test(head) && (o = head.lastIndexOf(head.endsWith("]") ? "[" : "{")) >= 0;) {
          if (head[o] === "{") init = true;
          head = head.slice(0, o).trimEnd();
        }
      }
      const m = /([A-Za-z_]\w*)\s*$/.exec(head);
      if (!m) return null;
      name = m[1]; at = m.index; head = head.slice(0, at);
    }
    if (isKeyword(name) || QUALIFIERS.test(name) || DECL_STOP.test(name)) return null;
    if (!typed) return UNTYPED_HEAD.test(head) ? { name, at, call, type: head, init } : null;
    // int A::b = 1 defines A's b; A::b = 1 only assigns it. Ts... args holds a pack.
    let type = head.replace(/(?:[A-Za-z_]\w*(?:\s*<[^<>]*>)?\s*::\s*)+$/, "").replace(/\.\.\./g, " ");
    for (let was; was !== type;) { was = type; type = type.replace(/<[^<>]*>/g, " "); }
    if (!TYPE.test(type)) return null;
    const words = type.match(/[A-Za-z_]\w*/g);
    if (!words.some(w => !QUALIFIERS.test(w)) || words.some(w => DECL_STOP.test(w))) return null;
    return { name, at, call, type: head, init };
  }
  // add(name, kind, at, body) for each name statement t declares; base: t's offset in the file. scope: "file" (a
  // namespace's too), "struct" or "local". bodied: t is the head of a body the outline did not read as a function.
  function statementDecls(t, base, scope, bodied, add) {
    t = t.replace(DECL_NOISE, spaces).replace(DECL_LEAD, spaces);
    const alias = /^(\s*(using|namespace)\s+)([A-Za-z_]\w*)\s*=/.exec(t);
    if (alias) { add(alias[3], alias[2] === "using" ? "typedef" : "namespace", base + alias[1].length, true); return; }
    if (/^\s*(?:using|friend|static_assert|namespace|return|goto|throw|delete|break|continue|case|do|else|co_return|co_yield)\b/.test(t)) return;
    const td = /^\s*typedef\b/.exec(t);
    if (td) t = spaces(td[0]) + t.slice(td[0].length);
    let kind = td ? "typedef" : scope === "struct" ? "field" : scope === "local" ? "local" : "variable", from = 0, typed = true;
    const tag = TAG_BODY.exec(t);
    if (tag) {                                // struct S { ... } s, *p: the names after the body, which holds no type
      if (tag[2] && scope === "local") add(tag[2], "struct", base + tag[1].length, true);   // the file's come from the outline
      from = t.indexOf("}", tag[0].length) + 1;
      if (!from) return;
      typed = false;
    } else if (!td) {
      const fwd = TAG_FORWARD.exec(t);
      if (fwd) { add(fwd[2], /^\s*enum/.test(t) ? "enum" : "struct", base + fwd[1].length, false); return; }
    }
    const raw = t.slice(from), f = blankNested(raw);
    const extern = /\bextern\b/.test(t);
    for (const [a, b] of topCommas(f)) {
      let d = declaratorOf(f.slice(a, b), raw.slice(a, b), typed);
      // a constructor's prototype has no type: in a struct, a call with only qualifiers in front declares one
      if (!d && typed && scope === "struct") {
        d = declaratorOf(f.slice(a, b).replace(/\b(?:__device__|__host__|__forceinline__|inline|explicit|constexpr)\b/g, spaces),
                         raw.slice(a, b), false);
        if (d && !d.call) d = null;
      }
      // a local A & b or A && b with no initialiser is an expression (has_bias && has_gelu), never a reference
      if (d && scope === "local" && /&/.test(d.type) && !d.init && !d.call) d = null;
      if (!d) { if (typed) return; continue; }       // no declaration, so the commas after it are an expression's
      typed = false;
      const fn = d.call && scope !== "local" && kind !== "typedef";
      add(d.name, fn ? "function" : kind, base + from + a + d.at, fn ? !!bodied : kind !== "variable" || !extern, d.type);
    }
  }
  // braces with each literal #if 0 group blanked to its #elif, #else or #endif (no other condition is read), and
  // those groups' [start, end) ranges. code: the text whose preprocessor lines stand.
  function withoutIfZero(code, braces) {
    const re = /^[ \t]*#[ \t]*(if|ifdef|ifndef|elif|else|endif)\b(.*)/gm, dead = [];
    let m, from = -1, depth = 0;
    while ((m = re.exec(code))) {
      if (from < 0) { if (m[1] === "if" && /^\s*0\s*$/.test(m[2])) { from = m.index + m[0].length; depth = 0; } }
      else if (m[1].startsWith("if")) depth++;
      else if (depth) { if (m[1] === "endif") depth--; }
      else { dead.push([from, m.index]); from = -1; }
    }
    if (from >= 0) dead.push([from, code.length]);
    if (!dead.length) return { live: braces, dead };
    const out = braces.split("");
    for (const [a, b] of dead) for (let k = a; k < b; k++) if (out[k] !== "\n") out[k] = " ";
    return { live: out.join(""), dead };
  }

  // Go to Definition's index of one file: {decls, byName, scan, live, place, locals}. decls: every name it declares
  // outside function bodies, {name, kind, at, body, member, within, line, col} (body: a definition, not only a
  // declaration; member: declared in a struct, or named A::x; within: the names of the structs and namespaces whose
  // braces hold it, outermost first, null for an anonymous one), from the outline (functions, structs, namespaces,
  // macros) and a walk over the statements between them (prototypes, variables, typedef and using aliases, enums and
  // their enumerators, members, forward declarations). live: the scan's text without its #if 0 groups. locals:
  // localsOf's cache.
  const NO_FRAMES = Object.freeze([]);
  function declarations(text) {
    const scan = outlineScan(text), { syms, braces, lineOf, closeBrace } = scan, n = braces.length;
    const { live, dead } = withoutIfZero(scan.code, braces);
    const place = (at) => ({ line: lineOf(at), col: at - braces.lastIndexOf("\n", at - 1) });
    const decls = [], frames = [];           // frames: the struct and namespace bodies open around the walk
    const inStruct = () => frames.length > 0 && frames[frames.length - 1].struct;
    const add = (name, kind, at, body) => decls.push({ name, kind, at, body, ...place(at),
      member: inStruct() || /::\s*$/.test(braces.slice(Math.max(0, at - 8), at)),
      within: frames.length ? frames.map(f => f.name) : NO_FRAMES });
    const bodyAt = new Map();                // the { of each outline symbol's body
    for (const s of syms) {
      if (s.open != null) bodyAt.set(s.open, s);
      if (s.kind === "macro" && !dead.some(([a, b]) => a <= s.at && s.at < b)) add(s.name, "macro", s.at, true);
    }
    // Statements end at ; and a body. A struct's or a namespace's body is walked; a function's, an initialiser's and
    // an enum's are skipped, the enum's enumerators read on the way. A symbol inside a skipped body (a struct in a
    // function) is never reached, so it is not the file's.
    const flat = live.split("");
    const blank = (a, b) => { for (let k = a; k < b; k++) flat[k] = " "; };
    let s = 0;
    for (let i = 0; i < n; i++) {
      const c = flat[i];
      if (c === ";") { statementDecls(flat.slice(s, i).join(""), s, inStruct() ? "struct" : "file", false, add); s = i + 1; }
      else if (c === "}") {
        const fr = frames.pop();
        // struct S { ... } s;: the statement goes on after the body, which it reads blank
        if (fr && fr.struct) { blank(fr.open + 1, i); s = fr.s0; } else s = i + 1;
      } else if (c === "{") {
        const sym = bodyAt.get(i);
        if (sym && sym.kind !== "struct" && sym.kind !== "namespace") {
          add(sym.name, "function", sym.at, true);
          i = sym.close; s = i + 1;
          continue;
        }
        const head = flat.slice(s, i).join(""), en = ENUM_HEAD.exec(head);
        // the outline reads enum class E { as a struct E, whose body here is an enum's
        const anon = /\b(?:struct|class|union)\s*$/.test(head);   // typedef struct { ... } Name
        if (!en && (sym || anon || /\b(?:namespace|extern)\s*$/.test(head))) {   // an anonymous namespace and extern "C" { too
          if (sym) add(sym.name, sym.kind, sym.at, true);
          frames.push({ struct: anon || (!!sym && sym.kind === "struct"), open: i, s0: s, name: sym ? sym.name : null });
          s = i + 1;
          continue;
        }
        const close = sym ? sym.close : closeBrace(i);
        if (en) {
          if (en[2]) add(en[2], "enum", s + en.index + 4 + en[1].length, true);
          const body = live.slice(i + 1, close), f = blankNested(body);
          for (const [a, b] of topCommas(f)) {
            const m = /^\s*([A-Za-z_]\w*)/.exec(f.slice(a, b));
            if (m) add(m[1], "enumerator", i + 1 + a + m[0].length - m[1].length, true);
          }
        } else if (!initialiser(head)) {                  // a body behind a macro the outline does not read
          statementDecls(head, s, inStruct() ? "struct" : "file", true, add);
          i = close; s = i + 1;
          continue;
        }
        blank(i + 1, close);
        i = close;
      }
    }
    const byName = new Map();
    for (const d of decls) { if (!byName.has(d.name)) byName.set(d.name, []); byName.get(d.name).push(d); }
    return { decls, byName, scan, live, place, locals: new Map() };
  }

  // Every parameter and local of function fn as {name, at, end}, in scope from at to end: its template parameters and
  // parameters to its body's end, a lambda's to its body's end, a declaration to the } of the block that holds it, and
  // a for, if, while or switch header's to the end of the statement it heads, an if's through its else. Read once per
  // index (one model version) and function, because Ctrl+mouse-move asks on every word.
  function localsOf(index, fn) {
    if (index.locals.has(fn)) return index.locals.get(fn);
    const { live, scan } = index, out = [];
    // in scope where the walk is, {name, at, depth, header}, deeper ones last, so a scope's end pops the tail
    const open = [], values = new Map();      // values: name -> how many of open have it and are no type
    // count * stride declares nothing when count is a local or a parameter: it is a product. A template parameter
    // and a local using, typedef, struct or enum name a type, so T* p and Scalar* p still declare p.
    const adder = (depth, header, isType) => (name, kind, at, body, type) => {
      const last = /([A-Za-z_]\w*)[\s*&]*$/.exec(type || "");
      if (last && /[*&]/.test(type) && values.get(last[1])) return;
      open.push({ name, at, depth, header, isType: isType || kind === "typedef" || kind === "struct" || kind === "enum" });
      if (!open[open.length - 1].isType) values.set(name, (values.get(name) || 0) + 1);
    };
    const leave = (gone, end) => {
      while (open.length && gone(open[open.length - 1])) {
        const x = open.pop();
        if (!x.isType) values.set(x.name, values.get(x.name) - 1);
        out.push({ name: x.name, at: x.at, end });
      }
    };
    const blanks = /\s*/y;                   // comments are blank in live, so else after one is found too
    const elseAfter = (i) => {
      blanks.lastIndex = i + 1; blanks.exec(live);
      const k = blanks.lastIndex;
      return live.startsWith("else", k) && !/\w/.test(live[k + 4] || "");
    };
    const list = (from, to, add) => {        // a parameter list, or a template's
      const raw = live.slice(from, to), f = blankNested(raw);
      for (const [a, b] of topCommas(f)) {
        const d = declaratorOf(f.slice(a, b), raw.slice(a, b), true);
        if (d) add(d.name, "parameter", from + a + d.at);
      }
    };
    const h = scan.declHead(fn.at).h;
    const tpl = /\btemplate\s*<((?:[^<>]|<[^<>]*>)*)>/.exec(live.slice(h, fn.at));
    if (tpl) { const e = h + tpl.index + tpl[0].length - 1; list(e - tpl[1].length, e, adder(-1, false, true)); }
    const paren = live.indexOf("(", fn.at + fn.name.length);
    let pe = paren;
    for (let d = 0; pe < fn.open; pe++) if (live[pe] === "(") d++; else if (live[pe] === ")" && --d === 0) break;
    list(paren + 1, pe, adder(-1, false));
    // Statements end at a ; outside parentheses, so a for header is one, and at a block's { and }.
    const parens = [];                       // the parenthesis depth around each open block
    let s = fn.open + 1, depth = 0, p = 0;
    const statement = (i, opens) => {
      const t = live.slice(s, i), ctl = CONTROL.exec(t);
      if (ctl) {                             // only the header's first clause declares
        let k = ctl[0].length;
        for (let d = 1; k < t.length && d; k++) if (t[k] === "(") d++; else if (t[k] === ")") d--;
        const head = t.slice(ctl[0].length, k - 1), semi = head.indexOf(";"), clause = semi < 0 ? head : head.slice(0, semi);
        // if (int x = f()), for (auto& v : list): a condition with no initialiser (if (a && b)) declares nothing
        const flatClause = blankNested(clause);
        if (INIT.test(flatClause) || /\{/.test(flatClause))
          statementDecls(clause, s + ctl[0].length, "local", false, adder(depth + 1, true));
        if (!opens && !elseAfter(i)) leave(x => x.header && x.depth > depth, i);   // an unbraced body ends at its ;
        return;
      }
      if (!opens && /^\s*else\b/.test(t)) { leave(x => x.header && x.depth > depth, i); return; }   // else use(x);
      statementDecls(t, s, "local", false, adder(depth, false));
      const lam = opens ? LAMBDA.exec(t) : null;
      if (lam && lam[1] != null) {
        const a = s + lam.index + lam[0].lastIndexOf("(" + lam[1]) + 1;
        list(a, a + lam[1].length, adder(depth + 1, false));
      }
    };
    for (let i = s; i < fn.close; i++) {
      const c = live[i];
      if (c === "(") p++;
      else if (c === ")") p = Math.max(0, p - 1);
      else if (c === ";" && !p) { statement(i, false); s = i + 1; }
      else if (c === "{") {
        if (initialiser(live.slice(s, i))) { i = scan.closeBrace(i); continue; }
        statement(i, true);
        parens.push(p); p = 0; depth++; s = i + 1;
      } else if (c === "}") {
        depth--; p = parens.pop() || 0;
        const elseNext = elseAfter(i);
        leave(x => x.depth > depth && !(elseNext && x.header && x.depth === depth + 1), i);
        s = i + 1;
      }
    }
    leave(() => true, fn.close);
    index.locals.set(fn, out);
    return out;
  }
  // The offset of the parameter or local named `name` that is in scope at off, the nearest one, or null, in the
  // innermost function whose declaration (its template head and return type too) holds off.
  function localDeclAt(index, off, name) {
    // each function with the start of its head, read once per index
    const fns = index.fns || (index.fns = index.scan.syms.filter(s => s.kind === "function" || s.kind === "kernel")
      .map(s => ({ s, h: index.scan.declHead(s.at).h })));
    let fn = null;
    for (const { s, h } of fns) if (h <= off && off < s.close && (!fn || s.at > fn.at)) fn = s;
    if (!fn) return null;
    let best = null;
    for (const x of localsOf(index, fn)) if (x.name === name && x.at <= off && off < x.end && (!best || x.at > best.at)) best = x;
    return best ? best.at : null;
  }

  // Where Go to Definition goes from offset off in file `here`, given the declarations index of it and of each other
  // project file: [{file, name, at, line, col}], file -1 for here or an index into others, or null when no declaration
  // names it (a keyword, a number, a built-in, a comment). The nearest parameter or local of the function around off
  // wins; else the definitions before the declarations, and this file's before the others'. On a definition it
  // answers the declarations elsewhere, and on a declaration the definitions, as IDEs do; several answers make
  // Monaco's Peek.
  function definitionsAt(here, off, others) {
    const code = here.scan.code, w = wordAt(code, off);
    if (!w || isKeyword(w.word) || !/^[A-Za-z_]\w*$/.test(w.word)) return null;
    const before = code.slice(Math.max(0, w.start - 32), w.start);
    if (/(?:^|\W)\d[\w.']*$/.test(before)) return null;            // the f of 1.f
    const member = /(?:(?:^|[^.])\.|->)\s*$/.test(before);          // a.x and p->x; in Ts... args, args is none
    const local = member ? null : localDeclAt(here, w.start, w.word);
    if (local != null) return [{ file: -1, name: w.word, at: local, ...here.place(local) }];
    let all = [];
    [here].concat(others).forEach((index, k) => (index.byName.get(w.word) || []).forEach(d => all.push({ d, file: k - 1 })));
    const self = all.find(c => c.file === -1 && c.d.at === w.start);
    // After a.x, or on a member's own name, only members answer. A bare name answers a member only when nothing else
    // has its name, so a type's name answers the type and not its constructors.
    if (member || (self && self.d.member)) all = all.filter(c => c.d.member);
    else if (all.some(c => !c.d.member)) all = all.filter(c => !c.d.member);
    if (!all.length) return null;
    let pick;
    if (self) {
      pick = all.filter(c => c !== self && c.d.body !== self.d.body);
      if (!pick.length) pick = [self];
    } else {
      const defs = all.filter(c => c.d.body);
      pick = defs.length ? defs : all;
      const mine = pick.filter(c => c.file === -1);
      if (mine.length) pick = mine;
    }
    return pick.map(c => ({ file: c.file, name: w.word, at: c.d.at, line: c.d.line, col: c.d.col }));
  }
  // Go to Symbol in the project (the palette's "$" rows): what each file's declarations index names outside function
  // bodies, as [{name, kind, file, line, col}] in file and then line order, file an index into indexes. A field is no
  // project symbol (locals and parameters are not in the index), and a name the project defines lists only its
  // definitions, so a header's prototype does not stand beside the function it declares. kind: the index's, with a
  // function the outline reads as a __global__ one named "kernel".
  function projectSymbols(indexes) {
    const defined = new Set(), out = [];
    indexes.forEach(ix => ix.decls.forEach(d => { if (d.body && d.kind !== "field") defined.add(d.name); }));
    indexes.forEach((ix, file) => {
      const kernels = new Set(ix.scan.syms.filter(s => s.kind === "kernel").map(s => s.at));
      const mine = ix.decls.filter(d => d.kind !== "field" && (d.body || !defined.has(d.name)));
      mine.sort((a, b) => a.at - b.at).forEach(d => out.push({ name: d.name, file, line: d.line, col: d.col,
        kind: d.kind === "function" && kernels.has(d.at) ? "kernel" : d.kind }));
    });
    return out;
  }
  // Monaco 0.55's indentation folding (indentRangeProvider.ts computeRanges, with the C++ language's #pragma region
  // markers), ported line for line so the provider keeps every fold Monaco gives without one; tests/js_srcide_logic.mjs
  // runs the shipped bundle's own copy against it. Copyright (c) Microsoft Corporation, MIT licence
  // (webui/vendor/monaco/LICENSE).
  const REGION_START = /^\s*#pragma\s+region\b/, REGION_END = /^\s*#pragma\s+endregion\b/;
  function indentLevel(line, tabSize) {
    let indent = 0, i = 0;
    for (; i < line.length; i++) {
      const ch = line.charCodeAt(i);
      if (ch === 32) indent++;
      else if (ch === 9) indent = indent - indent % tabSize + tabSize;
      else break;
    }
    return i === line.length ? -1 : indent;
  }
  function indentRanges(lines, tabSize, limit) {
    const out = [], occ = [];
    const keep = (r, indent) => { out.push(r); if (indent < 1000) occ[indent] = (occ[indent] || 0) + 1; };
    const prev = [{ indent: -1, endAbove: lines.length + 1, line: lines.length + 1 }];
    for (let ln = lines.length; ln > 0; ln--) {
      const text = lines[ln - 1], indent = indentLevel(text, tabSize);
      let p = prev[prev.length - 1];
      if (indent === -1) continue;              // C++ is not off-side: a blank line ends no block
      if (REGION_START.test(text)) {
        let k = prev.length - 1;
        while (k > 0 && prev[k].indent !== -2) k--;
        if (k > 0) {                            // else no end marker below: an ordinary line
          prev.length = k + 1; p = prev[k];
          keep({ start: ln, end: p.line, kind: "region" }, indent);
          p.line = ln; p.indent = indent; p.endAbove = ln;
          continue;
        }
      } else if (REGION_END.test(text)) {
        prev.push({ indent: -2, endAbove: ln, line: ln });
        continue;
      }
      if (p.indent > indent) {
        do { prev.pop(); p = prev[prev.length - 1]; } while (p.indent > indent);
        const end = p.endAbove - 1;
        if (end - ln >= 1) keep({ start: ln, end }, indent);
      }
      if (p.indent === indent) p.endAbove = ln;
      else prev.push({ indent, endAbove: ln, line: ln });
    }
    out.reverse();
    // Past the region limit Monaco keeps the shallowest indentation levels whole, then the first of the next level.
    limit = limit || 5000;
    if (out.length <= limit) return out;
    let kept = 0, cut = occ.length;
    for (let l = 0; l < occ.length; l++) {
      if (!occ[l]) continue;
      if (occ[l] + kept > limit) { cut = l; break; }
      kept += occ[l];
    }
    return out.filter(r => { const u = indentLevel(lines[r.start - 1], tabSize); return u < cut || (u === cut && kept++ < limit); });
  }

  // Folding ranges [{start, end, kind, fn}] (1-based lines; the start line stays visible). A provider replaces Monaco's
  // indentation folding, so its indentation ranges come first, and a provider gives one range per start line, none
  // crossing another (Monaco drops one of a crossing pair). Then:
  //   - a function, from its name line to its body's end (fn: true), when the outline is sure of the body: its closing
  //     brace exists and every #if branch inside leaves the brace depth where it found it. It replaces a shorter
  //     indentation range on its name line (one cut short by a column-0 #pragma or #if, or an Allman brace after a
  //     parameter list), so that line's fold hides more than Monaco's would, and the ranges that start inside stay. A
  //     range that reaches past the body, or one it would cross, keeps its place, and the function then has no range
  //     of its own;
  //   - kind "comment" (what Fold All Block Comments folds): a run of two or more lines that start with //, or a /* */
  //     or a continued // over two or more lines. A comment that starts its line takes the place of a range on that
  //     line only when the range holds nothing but the comment's lines; otherwise the code's fold wins and the comment
  //     folds only with Collapse all. A comment that would cross a fold is cut back to where it nests, before a fold
  //     starting inside it or at the end of one it starts in, and is dropped when less than two lines are left.
  // Monaco keeps at most 5000 regions from a provider, so a function or comment range on a line of its own is added only
  // while the indentation ranges leave room, and Monaco never drops one of those for it.
  function foldRanges(text, syms, tabSize) {
    text = String(text || "");
    const comments = [];
    const code = blankNonCode(text, comments);
    const lineOf = lineIndex(text);
    const lines = text.split("\n").map(l => l.replace(/\r$/, ""));
    const codeLines = code.split("\n"), braceLines = noDirectives(code, text).split("\n");
    const byStart = new Map();
    indentRanges(lines, tabSize || 4).forEach(r => byStart.set(r.start, r));
    let room = 5000 - byStart.size;          // new start lines Monaco's region limit still takes
    const cross = (a, r) => (a.start < r.start && r.start <= a.end && a.end < r.end)
      || (r.start < a.start && a.start <= r.end && r.end < a.end);
    const crossing = (r, skip) => { for (const a of byStart.values()) if (a !== skip && cross(a, r)) return a; return null; };
    const OPEN = /^\s*#\s*if(?:n?def)?\b/, MID = /^\s*#\s*(?:elif|elifdef|elifndef|else)\b/, END = /^\s*#\s*endif\b/;
    const sure = (f) => {
      if ((codeLines[f.endLine - 1] || "").indexOf("}") < 0) return false;
      const at = [];                         // the brace depth at each open #if
      let depth = 0;
      for (let l = f.line; l <= f.endLine; l++) {
        const t = codeLines[l - 1] || "";
        if (OPEN.test(t)) { at.push(depth); continue; }
        if (MID.test(t) || END.test(t)) {
          if (!at.length || at[at.length - 1] !== depth) return false;
          if (END.test(t)) at.pop();
          continue;
        }
        for (const ch of braceLines[l - 1] || "") if (ch === "{") depth++; else if (ch === "}") depth--;
      }
      return depth === 0 && !at.length;
    };
    for (const f of syms || outline(text)) {
      if ((f.kind !== "function" && f.kind !== "kernel") || !sure(f)) continue;
      const end = /^\s*\}/.test(codeLines[f.endLine - 1]) ? f.endLine - 1 : f.endLine;
      if (end <= f.line) continue;
      const at = byStart.get(f.line), r = { start: f.line, end, fn: true };
      if (at && at.end === end) { at.fn = true; continue; }
      if ((at && at.end > end) || crossing(r, at)) continue;
      if (!at && room-- <= 0) continue;
      byStart.set(f.line, r);
    }
    const offerComment = (r, own) => {
      while (r.end > r.start) {
        const at = byStart.get(r.start);
        if (at && !(own && !at.kind && !at.fn && at.end <= r.end)) return;
        const a = crossing(r, at);
        if (!a) { if (at || room-- > 0) byStart.set(r.start, r); return; }
        r = { start: r.start, end: a.start > r.start ? a.start - 1 : a.end, kind: "comment" };
      }
    };
    const own = [], trailing = [];
    let run = null;
    const endRun = () => { if (run && run.end > run.start) own.push(run); run = null; };
    for (const c of comments) {
      const s = lineOf(c.start), e = lineOf(Math.max(c.start, c.end - 1));
      const first = !text.slice(text.lastIndexOf("\n", c.start - 1) + 1, c.start).trim();
      if (first && !c.block) {
        if (run && run.end === s - 1) run.end = e;
        else { endRun(); run = { start: s, end: e, kind: "comment" }; }
        continue;
      }
      endRun();
      if (e > s) (first ? own : trailing).push({ start: s, end: e, kind: "comment" });
    }
    endRun();
    own.forEach(r => offerComment(r, true));
    trailing.forEach(r => offerComment(r, false));
    return [...byStart.values()].sort((a, b) => a.start - b.start).map(r => {
      const o = { start: r.start, end: r.end };
      if (r.kind) o.kind = r.kind;
      if (r.fn) o.fn = true;
      return o;
    });
  }
  function enclosingSymbol(syms, line) {
    let best = null;
    for (const s of syms || []) {
      if (s.kind === "macro") continue;
      if (line >= s.line && line <= s.endLine &&
          (!best || (s.endLine - s.line) <= (best.endLine - best.line))) best = s;
    }
    return best;
  }

  function includeAt(lineText) {
    const m = /^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>)/.exec(String(lineText || ""));
    return m ? { target: m[1] || m[2], system: !m[1] } : null;
  }
  function joinRel(dir, rel) {
    const parts = (dir ? dir.split("/") : []).filter(Boolean);
    for (const seg of String(rel).split("/")) {
      if (!seg || seg === ".") continue;
      if (seg === "..") { if (!parts.length) return null; parts.pop(); }
      else parts.push(seg);
    }
    return parts.join("/");
  }
  // Relative to the including file first, then the exact path, a path ending "/target", then the base name.
  function resolveInclude(target, paths, fromPath) {
    target = String(target || "");
    const list = (paths || []).filter(Boolean);
    if (!target) return null;
    if (fromPath != null) {
      const dir = String(fromPath).indexOf("/") >= 0 ? String(fromPath).replace(/\/[^/]*$/, "") : "";
      const rel = joinRel(dir, target);
      if (rel && list.indexOf(rel) >= 0) return rel;
    }
    target = target.replace(/^(?:\.\.?\/)+/, "");
    if (list.indexOf(target) >= 0) return target;
    const suf = list.find(p => p.endsWith("/" + target));
    if (suf) return suf;
    const base = target.split("/").pop();
    return list.find(p => p.split("/").pop() === base) || null;
  }

  // For PTX inside asm strings: cp.async.cg.shared.global, %laneid, shared::cluster.
  function dottedAt(lineText, col) {         // col: 0-based index into lineText
    const s = String(lineText || "");
    const ok = (c) => /[A-Za-z0-9_.:%]/.test(c);
    let a = col, b = col;
    if (!(a < s.length && ok(s[a])) && a > 0 && ok(s[a - 1])) { a--; b = a; }
    if (!(a < s.length && ok(s[a]))) return null;
    while (a > 0 && ok(s[a - 1])) a--;
    while (b < s.length && ok(s[b])) b++;
    let tok = s.slice(a, b).replace(/^[.:]+|[.:]+$/g, "");
    if (!tok) return null;
    return { start: a, end: b, token: tok };
  }

  const SHORTCUTS = [
    ["Ctrl/⌘+Enter", "Build: compile the kernel and refresh every pane"],
    ["Ctrl/⌘+S", "Build (same as Ctrl+Enter; never the browser's save dialog)"],
    ["F1", "Editor commands: build, run, time, Warp timeline, CUDA trace, NCU profile, and every editor command with its keys"],
    ["Ctrl/⌘+F · Ctrl/⌘+H", "Find · find and replace"],
    ["F3 · Shift+F3", "Next · previous match"],
    ["Control+G", "Go to line"],
    ["Ctrl+Shift+O", "Go to symbol in this file (kernels, functions, structs)"],
    ["Ctrl/⌘+Alt+O", "Go to symbol in project: every name your C, C++ and CUDA files declare, in the command palette"],
    ["F2", "Rename the symbol in this file"],
    ["F8 · Shift+F8", "Next · previous problem from the last build"],
    ["F12", "Go to the definition of the name under the cursor in your own files, or open the file an #include names (also Ctrl/⌘+click)"],
    ["Ctrl/⌘+D", "Add the next match of the selection as a cursor"],
    ["Ctrl+Shift+L", "Select every match of the selection"],
    ["Alt+Click", "Add a cursor"],
    ["Ctrl/⌘+/", "Toggle line comment"],
    ["Shift+Alt+A", "Toggle block comment"],
    ["Alt+↑ / Alt+↓", "Move line up / down"],
    ["Shift+Alt+↑ / ↓", "Copy line up / down"],
    ["Ctrl+Shift+K", "Delete line"],
    ["Ctrl+Shift+[ / ]", "Fold / unfold"],
    ["Ctrl+K Ctrl+0 · Ctrl+K Ctrl+J", "Fold all · unfold all"],
    ["Ctrl+Shift+\\", "Jump to the matching bracket"],
    ["Shift+Alt+→ / ←", "Expand / shrink the selection"],
    ["A− · A+ (status bar)", "Source text only: smaller · bigger (the ⋯ drawer's Size group has the rest)"],
    ["Control+Space", "Completions (CUDA builtins, snippets, words from the file)"],
    ["Alt+I (⌥I)", "Open the inline SASS line at the cursor in the ISA Atlas"],
  ];
  // Every row is a key a handler reads (cmdk.js, settingsdialog.js, uisize.js, sasssearch.js, panes.js, Monaco).
  const KEYS_ANYWHERE = [
    ["Mod+K · Mod+Shift+P", "Command palette: every action, pane, kernel and setting by name (Mod+Shift+P inside a code editor)"],
    ["Mod+,", "Settings"],
    ["Alt+N (⌥N)", "New kernel from a template"],
    ["Alt+= · Alt+- · Alt+0 (macOS: ⌃= ⌃- ⌃0)", "UI scale: every pane and the header bigger · smaller · 100%. Mod+= · Mod+- · Mod+0 stay the browser's zoom"],
    ["Esc", "Close the open dialog, menu or floating box; with none open, unpin the highlight"],
    ["Tab · Shift+Tab", "Next · previous control. In a code editor: indent · outdent"],
  ];
  const KEYS_SASS = [
    ["Mod+F", "Find in the SASS listing (click the pane first). In the SASS editor: the editor's own find"],
    ["Enter · Shift+Enter", "Next · previous match, in the find bar"],
    ["F3 · Mod+G", "Next match, with the find bar open"],
    ["Alt+C · Alt+W · Alt+R", "Find bar: match case · whole word · regular expression"],
    ["Esc", "Close the find bar; again, unpin the highlighted row"],
    ["Enter · Space", "On a focused opcode: open it in the ISA Atlas"],
    ["Alt+I (⌥I)", "Open the selected SASS row in the ISA Atlas"],
  ];
  const KEYS_EXEC = [
    ["← / → · Home / End", "In the tab strip: the previous / next tab · the first / last"],
    ["Enter · Space", "On an Overview card: open its tab (the focus goes to the tab)"],
    ["↑ / ↓ · Home / End", "Warp timeline warp labels and SASS trace records: move along them (one Tab stop each)"],
    ["Enter · Space", "On a warp label: focus that warp · on a record or a top wait: pin it"],
    ["W / S · A / D · 0 · F", "Warp timeline, its canvas focused: zoom in / out · pan · reset · fit the selection"],
    ["← / →", "Warp timeline: with a pinned tip open, its warp's previous / next item, as the tip's arrows; else pan"],
    ["N / P · C", "Warp timeline: next / previous pinned point · copy the pinned tip"],
    ["F", "On a SASS trace record: follow its register"],
    ["Esc", "Close the open fold and return to its summary; close a pinned tip; leave the timeline's full window"],
  ];
  function shortcutGroups(mac) {
    const face = (k) => String(k).replace(/Ctrl\/⌘|Ctrl|Mod/g, mac ? "⌘" : "Ctrl")
      .replace(/Control/g, mac ? "⌃" : "Ctrl");
    const rows = (t) => t.map(([k, w]) => [face(k), face(w)]);
    return [
      { title: "Anywhere", rows: rows(KEYS_ANYWHERE) },
      { title: "SASS pane", rows: rows(KEYS_SASS) },
      { title: "Execution pane", rows: rows(KEYS_EXEC) },
      { title: "Source editor", rows: rows(SHORTCUTS) },
    ];
  }

  // The dialog's two columns, split after the group that leaves their row counts closest, so neither column scrolls alone.
  function shortcutColumns(groups) {
    const n = groups.map(g => g.rows.length), total = n.reduce((a, b) => a + b, 0);
    let best = 1, gap = Infinity;
    for (let k = 1, left = 0; k < groups.length; k++) {
      left += n[k - 1];
      if (Math.abs(total - 2 * left) < gap) { gap = Math.abs(total - 2 * left); best = k; }
    }
    return [groups.slice(0, best), groups.slice(best)];
  }

  function markOffText(name, why, most = 64) {
    let w = String(why || "").replace(/^block \d+: /, "");
    if (w.length > most) w = w.slice(0, most).replace(/\s+\S*$/, "") + /* not a wait: an abbreviated value or static text. */ "…";
    return "◇ " + name + ": " + w;
  }

  // A source mark's file is joined to the artifact's files by path: the same path, else the one file whose path ends in
  // the origin's components or vice versa. Two candidates are no answer, and a basename alone never joins two files.
  const normPath = (p) => String(p == null ? "" : p).replace(/\\/g, "/")
    .replace(/\/{2,}/g, "/").replace(/^(?:\.\/)+/, "");
  function fileOfOrigin(files, origin) {
    const want = normPath(origin);
    if (!want) return null;
    const own = files.filter(f => !f.extra && !f.lib);
    const exact = own.filter(f => normPath(f.path) === want);
    if (exact.length) return exact.length === 1 ? exact[0] : null;
    const ends = (a, b) => a.endsWith("/" + b);
    const near = own.filter(f => { const p = normPath(f.path); return !!p && (ends(p, want) || ends(want, p)); });
    return near.length === 1 ? near[0] : null;
  }

  // Inline SASS help by place (cudahelp.js INLINE): which part of a __sass__, __trace_diff__ or __ref__ construct
  // the cursor is in, and the row for the word under it there. Only a hover or a completion request runs this.
  const CONSTRUCTS = ["__sass__", "__trace_diff__", "__ref__"];
  const skipWs = (t, i) => { while (i < t.length && /\s/.test(t[i])) i++; return i; };
  // The bracket closing the one at `open`, or -1 when the text ends first; strings, characters and comments are skipped.
  function closeOf(text, open) {
    const o = text[open], c = o === "(" ? ")" : "}";
    for (let i = open, d = 0; i < text.length; i++) {
      const ch = text[i];
      if (ch === "/" && (text[i + 1] === "/" || text[i + 1] === "*")) {
        const e = text[i + 1] === "/" ? text.indexOf("\n", i) : text.indexOf("*/", i + 2);
        if (e < 0) return -1;
        i = text[i + 1] === "/" ? e : e + 1;
      } else if (ch === '"' || (ch === "'" && !ID_CH.test(text[i - 1] || ""))) {   // 1'000 is a number
        let j = i + 1;
        while (j < text.length && text[j] !== ch && text[j] !== "\n") j += text[j] === "\\" ? 2 : 1;
        i = j;
      } else if (ch === o) d++;
      else if (ch === c && --d === 0) return i;
    }
    return -1;
  }
  function openerBefore(text, from) {
    let at = -1, token = null;
    for (const t of CONSTRUCTS) {
      let i = text.lastIndexOf(t, from);
      while (i >= 0 && ((i > 0 && ID_CH.test(text[i - 1])) || ID_CH.test(text[i + t.length] || "")))
        i = i > 0 ? text.lastIndexOf(t, i - 1) : -1;
      if (i > at) { at = i; token = t; }
    }
    return at < 0 ? null : { at, token };
  }
  // undefined: `off` is outside this construct; null: on its token, which the table's own row answers.
  function contextIn(text, off, at, token) {
    if (off < at + token.length) return null;
    let i = skipWs(text, at + token.length), open = -1, close = -1, binders = null;
    if (token !== "__ref__") {
      if (text[i] !== "(") return undefined;
      open = i; close = closeOf(text, i);
      if (off > open && (close < 0 || off <= close)) return { where: "binders", token, open, close };
      if (close < 0) return undefined;
      binders = text.slice(open + 1, close);
      i = skipWs(text, close + 1);
    }
    if (text[i] !== "{") return undefined;
    const bc = closeOf(text, i);
    if (off > i && (bc < 0 || off <= bc)) return { where: "body", token, open, close, binders };
    if (bc < 0) return undefined;
    const e = skipWs(text, bc + 1);
    if (!text.startsWith("else", e) || ID_CH.test(text[e + 4] || "")) return undefined;
    if (off >= e && off < e + 4) return { where: "else", token, start: e, end: e + 4 };
    const eo = skipWs(text, e + 4), ec = text[eo] === "{" ? closeOf(text, eo) : -2;
    return ec !== -2 && off > eo && (ec < 0 || off <= ec) ? { where: "elsebody", token } : undefined;
  }
  // The text with comments and string and character literals blanked (blankNonCode), so an opener or a
  // bracket written inside one is never read as code, as the inline SASS rewriter skips them. One entry
  // is kept, because a hover and its completion ask about the same text.
  let codeMemo = { text: null, code: null };
  function codeOf(text) {
    if (codeMemo.text !== text) codeMemo = { text, code: blankNonCode(text) };
    return codeMemo.code;
  }
  // {where: "binders" | "body" | "else" | "elsebody", token, ...} or null outside every construct. A construct
  // nested in another's CUDA body is found first; past its end the search goes on to the one around it.
  function sassContextAt(text, off) {
    text = String(text || "");
    if (off == null || off < 0 || off > text.length) return null;
    const code = codeOf(text);
    let from = off;
    for (let tries = 0; tries < 8 && from >= 0; tries++) {
      const op = openerBefore(code, from);
      if (!op) return null;
      const r = contextIn(code, off, op.at, op.token);
      if (r !== undefined) return r;
      from = op.at - 1;
    }
    return null;
  }
  // The depth of `pos` inside a binder list, and the word before its innermost open parenthesis.
  function binderSpot(text, open, pos) {
    const stack = [];
    for (let i = open + 1; i < pos; i++) {
      const ch = text[i];
      if (ch === '"') { let j = i + 1; while (j < pos && text[j] !== '"') j += text[j] === "\\" ? 2 : 1; i = j; }
      else if ("([{".includes(ch)) stack.push(i);
      else if (")]}".includes(ch) && stack.length) stack.pop();
    }
    if (!stack.length) return { depth: 0, head: null };
    let b = stack[stack.length - 1];
    while (b > 0 && /\s/.test(text[b - 1])) b--;
    let a = b;
    while (a > 0 && ID_CH.test(text[a - 1])) a--;
    return { depth: stack.length, head: text.slice(a, b) };
  }
  const SPAN_TOKEN = /^(?:!|[SsYyWwRrBb][-0-9,]*)$/;
  function isSpan(group) {
    let b = group.slice(1, -1).trim();
    if (b[0] === "!") b = b.slice(1).trim();
    const toks = b.split(/\s+/).filter(Boolean);
    return toks.length > 0 && toks.every(t => SPAN_TOKEN.test(t)) && toks.some(t => /^[Ss]/.test(t));
  }
  const ROLE_WIDTH = /^(inout|in|out)(_\w+?)?(_array)?$/;
  const REG_LIKE = /^(?:U?P[0-6T]|UPT|R\d+|RZ|UR\d+|URZ)$/;
  const MODE_CH = /[A-Za-z0-9_+-]/;
  // The page loads vreg_names.js first and node requires it. The index worker has neither, and never calls the
  // inline SASS helpers that read it, so there it stays null rather than throwing before the worker starts.
  const VregNames = globalThis.VregNames || (typeof require === "function" ? require("./vreg_names.js") : null);
  // True where an operand's reuse flag may stand. `lead` is the row up to the flag's dot: past a span, a guard
  // and the opcode, right after an operand (syntax.py long_reuse). A directive's row (.mark tile.r), a string, a
  // comment and a number (1.) hold no operand there. `above` is the text before the row, which may leave a
  // block comment open over it.
  function reuseFlagFits(lead, above = "") {
    let row = lead;
    if (above.lastIndexOf("/*") > above.lastIndexOf("*/")) {
      const close = row.indexOf("*/");
      if (close < 0) return false;
      row = row.slice(close + 2);
    }
    row = row.replace(/\/\*.*?\*\//g, " ");
    if (row.includes("/*") || row.split('"').length % 2 === 0) return false;
    const head = /^\s*(?:\{[^{}]*\}\s*)?(?:@\S+\s+)?(\S+)(\s?)/.exec(row);
    if (!head || head[1][0] === "." || !head[2]) return false;
    return /[\p{L}\p{N}_\]|}\-]$/u.test(row) && !/^\d/.test(/[\w$.]*$/.exec(row)[0]);
  }
  // {row, start, end} for the inline SASS word at `off`, or null. H is the CudaHelp table.
  function inlineHelpAt(text, off, H) {
    text = String(text || "");
    if (!H || !H.inline) return null;
    const ctx = sassContextAt(text, off);
    if (!ctx) return null;
    const hit = (row, start, end) => (row ? { row, start, end } : null);
    if (ctx.where === "else") return hit(H.inline("else", ctx.token), ctx.start, ctx.end);
    if (ctx.where === "binders") {
      const w = wordAt(text, off);
      if (!w) return null;
      const spot = binderSpot(text, ctx.open, w.start);
      if (spot.depth === 0) {               // an item's own word: a role, a width or an option
        const m = ROLE_WIDTH.exec(w.word);
        return hit(H.inline("binders", (m && (m[3] || m[2])) || w.word), w.start, w.end);
      }
      if (spot.depth !== 1 || spot.head !== "sched") return null;     // a variable or an expression
      let s = w.start, e = w.end;
      while (s > 0 && MODE_CH.test(text[s - 1])) s--;
      while (e < text.length && MODE_CH.test(text[e])) e++;
      const whole = H.inline("sched", text.slice(s, e));
      return whole ? hit(whole, s, e) : hit(H.inline("sched", w.word), w.start, w.end);
    }
    if (ctx.where !== "body" || ctx.token !== "__sass__") return null;   // the other bodies are CUDA
    const ls = text.lastIndexOf("\n", off - 1) + 1;
    let le = text.indexOf("\n", off);
    if (le < 0) le = text.length;
    const line = text.slice(ls, le), col = off - ls, cut = line.indexOf("//");
    if (cut >= 0 && cut <= col) return null;
    const so = line.lastIndexOf("{", col), sc = line.indexOf("}", col);
    if (so >= 0 && sc >= 0 && line.lastIndexOf("}", col - 1) < so && isSpan(line.slice(so, sc + 1))) {
      const w = wordAt(text, off);
      if (w && w.start > ls + so && w.end <= ls + sc) return hit(H.inline("span", w.word[0].toUpperCase()), w.start, w.end);
      return hit(H.inline("body", "{span}"), ls + so, ls + sc + 1);
    }
    let w = wordAt(text, off);
    if (!w && /[$!.]/.test(text[off] || "")) w = wordAt(text, off + (text[off] === "!" && text[off + 1] === "$" ? 2 : 1));
    if (!w || w.start < ls || w.end > le) return null;
    const pre = text[w.start - 1] || "";
    if (pre === "." && /^\s*$/.test(text.slice(ls, w.start - 1)))
      return hit(H.inline("body", "." + w.word), w.start - 1, w.end);
    // The reuse flag after an operand, long or short: $x.reuse, R4.r, $q.w.r.
    if (pre === "." && (w.word === "reuse" || w.word === "r") && reuseFlagFits(text.slice(ls, w.start - 1), text.slice(0, ls)))
      return hit(H.inline("body", "reuse"), w.start - 1, w.end);
    const conditional = /^\s*#[ \t]*(?:if|ifdef|ifndef|elif|else|endif)$/.test(text.slice(ls, w.end));
    if (conditional) return hit(H.inline("body", "#if"), ls + line.indexOf("#"), w.end);
    let base = w;
    if (pre === ".") {                      // a member: $x.lo, $v.y, Q0.z
      let a = w.start - 1;
      while (a > 0 && ID_CH.test(text[a - 1])) a--;
      base = { start: a, end: w.start - 1, word: text.slice(a, w.start - 1) };
    }
    const sig = text[base.start - 1] || "";
    if (sig === "$") {
      const last = text[base.start - 2] === "!";
      return hit(H.inline("body", last ? "!name" : "$name"), base.start - (last ? 2 : 1), w.end);
    }
    // A virtual register, read from the line as the assembler reads it: a name may hold a `-` (V-tmp, UQacc-Dtmp),
    // which ends a word, and !Dst and #Dsize name no register. A label of the text stays a label: `BRA Done`.
    const reg = VregNames.regAt(line, base.end - 1 - ls);
    // and a binder of the block keeps its name: !VPtr under in(VPtr) is that binder's last use
    const binder = reg && sig === "!" && binderNames(ctx.binders).some((b) => b.name === base.word);
    if (reg && !binder && !(reg.named && VregNames.isLabel(text, line, reg)))
      return hit(H.inline("body", reg.cls), ls + reg.start, Math.max(ls + reg.end, w.end));
    if (REG_LIKE.test(base.word)) return null;
    if (sig === "!") return hit(H.inline("body", "!name"), base.start - 1, w.end);
    if (w.word === "desc" && text.startsWith("[AUTO]", w.end)) return hit(H.inline("body", "desc[AUTO]"), w.start, w.end + 6);
    if (w.word === "AUTO" && text.slice(w.start - 5, w.start) === "desc[")
      return hit(H.inline("body", "desc[AUTO]"), w.start - 5, w.end + 1);
    if (/^\s*$/.test(text.slice(ls, w.start)) && /^\s*:/.test(text.slice(w.end, le)))
      return hit(H.inline("body", "label:"), w.start, w.end);
    return null;
  }
  // The names a binder list binds, [{name, suffix}]. in_128_array(4, rows) binds the array `rows`, as
  // in_128(rows[4]) does (syntax.py _array_helper). A cycles(t) binder is left out: the body never names t.
  const BINDER_ITEM = /(?:^|,)\s*(?:inout|in|out)(_(?:2x128|2x32|4x32|x128|32|64|128))?(?:_array\s*\((?:[^,()]|\([^()]*\))*,|\s*\()\s*([A-Za-z_]\w*)/g;
  function binderNames(head) {
    return [...String(head || "").matchAll(BINDER_ITEM)].map((m) => ({ name: m[2], suffix: m[1] || "" }));
  }
  // The completions that fit the cursor's place, or null where the plain CUDA list fits. Each item:
  // {label, insert, snippet, detail, doc, from (the offset its replacement starts at), sort}.
  function inlineCompletions(text, off, H) {
    text = String(text || "");
    if (!H || !H.INLINE) return null;
    const ctx = sassContextAt(text, off);
    if (!ctx || ctx.token === "__ref__" || (ctx.where !== "binders" && ctx.where !== "body")) return null;
    let ws = off;
    while (ws > 0 && ID_CH.test(text[ws - 1])) ws--;
    const item = (row, label, insert, from, sort) => ({ label, insert, from, sort: sort || "1",
      snippet: /\$\{\d/.test(insert), detail: row ? row.sig : "", doc: row ? row.doc : "" });
    if (ctx.where === "binders") {
      const spot = binderSpot(text, ctx.open, ws);
      if (spot.depth === 1 && spot.head === "sched") {
        let from = ws;
        while (from > 0 && MODE_CH.test(text[from - 1])) from--;
        return H.INLINE.filter(r => r.ctx === "sched" && !r.means).map(r => item(r, r.name, r.name, from));
      }
      if (spot.depth !== 0) return null;
      const rows = H.INLINE.filter(r => r.ctx === "binders");
      // a __trace_diff__ binds plain variables: roles and widths, no block options
      const out = rows.filter(r => r.name[0] !== "_" && (r.role || ctx.token === "__sass__"))
        .map(r => item(r, r.name, r.insert || r.name, ws, r.role ? "0" : "1"));
      for (const role of rows.filter(r => r.role))
        for (const wd of rows.filter(r => r.name[0] === "_"))
          out.push(item(wd, role.name + wd.name, role.name + (wd.insert || wd.name + "(${1:name})"), ws, "2"));
      return out;
    }
    if (ctx.token !== "__sass__") return null;            // __trace_diff__ bodies are CUDA
    const ls = text.lastIndexOf("\n", ws - 1) + 1, lead = text.slice(ls, ws);
    if (lead.includes("//")) return [];
    const out = [];
    if (/^\s*\.?$/.test(lead)) {
      const from = text[ws - 1] === "." ? ws - 1 : ws;
      for (const r of H.INLINE) if (r.ctx === "body" && r.name[0] === ".") out.push(item(r, r.name, r.insert || r.name, from, "0"));
    }
    if (text[ws - 1] === ".") {                           // a directive or a member, never a binder
      // After an operand, the reuse flag in both of its spellings.
      if (reuseFlagFits(lead.slice(0, -1), text.slice(0, ls)))
        for (const word of [".reuse", ".r"]) out.push(item(H.inline("body", "reuse"), word, word, ws - 1));
      return out;
    }
    const ref = H.inline("body", "$name"), from = text[ws - 1] === "$" ? ws - 1 : ws;
    const seen = new Set();
    for (const { name } of binderNames(ctx.binders)) {
      if (seen.has(name)) continue;
      seen.add(name);
      out.push(item(ref, "$" + name, "$" + name, from));
    }
    if (!/^\s*\.?$/.test(lead)) out.push(item(H.inline("body", "desc[AUTO]"), "desc[AUTO]", "desc[AUTO]", ws, "2"));
    return out;
  }

  const PURE = { wordAt, occurrences, selectionMatches, outline, declarations, definitionsAt, projectSymbols, foldRanges, indentRanges, enclosingSymbol,
                 includeAt, resolveInclude, dottedAt, isKeyword, blankNonCode, SHORTCUTS, shortcutGroups, shortcutColumns,
                 sassContextAt, inlineHelpAt, inlineCompletions, binderNames };
  PURE.markOffText = markOffText;
  PURE.fileOfOrigin = fileOfOrigin;
    PURE.lineIndex = lineIndex;
    PURE.noDirectives = noDirectives;
    PURE.outlineScan = outlineScan;
    PURE.localsOf = localsOf;
    PURE.localDeclAt = localDeclAt;
    return PURE;
  }

  const PURE = buildIndexModule();

  function workerEntry() {
    const api = buildIndexModule();
    self.onmessage = function (e) {
      const msg = e.data || {};
      try {
        let res = null;
        if (msg.op === "outlineScan") {
          const sc = api.outlineScan(msg.text);
          res = { syms: sc.syms };
        } else if (msg.op === "outline") {
          res = api.outline(msg.text);
        } else if (msg.op === "foldRanges") {
          res = api.foldRanges(msg.text, msg.syms, msg.tabSize);
        } else if (msg.op === "indexAll") {
          // no declarations: their index holds closures (scan.lineOf, place), which cannot cross to the page,
          // so the page builds it itself when it first needs it (srcide.js modelDecls)
          const sc = api.outlineScan(msg.text);
          res = { syms: sc.syms, folds: api.foldRanges(msg.text, sc.syms, msg.tabSize) };
        }
        self.postMessage({ id: msg.id, ok: true, res });
      } catch (err) {
        self.postMessage({ id: msg.id, ok: false, error: String(err && err.message || err) });
      }
    };
  }

  let worker = null, workerUrl = null, workerDead = false, nextId = 1;
  const inflight = new Map();

  function ensureWorker() {
    if (worker) return worker;
    if (workerDead || typeof Worker !== "function" || typeof Blob !== "function"
        || typeof URL === "undefined" || typeof URL.createObjectURL !== "function") return null;
    try {
      const code = "\"use strict\";\n"
        + buildIndexModule.toString() + "\n"
        + "(" + workerEntry.toString() + ")();\n";
      workerUrl = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
      worker = new Worker(workerUrl);
      worker.onmessage = function (e) {
        const msg = e.data || {};
        const p = inflight.get(msg.id);
        if (!p) return;
        inflight.delete(msg.id);
        if (msg.ok) p.resolve(p.hydrate ? p.hydrate(msg.res) : msg.res);
        else p.reject(new Error(msg.error || "worker index failed"));
      };
      worker.onerror = function () {
        workerDead = true;
        if (worker) { try { worker.terminate(); } catch (e) {} worker = null; }
        if (workerUrl) { try { URL.revokeObjectURL(workerUrl); } catch (e) {} workerUrl = null; }
        for (const p of inflight.values()) p.fallback();
        inflight.clear();
      };
      return worker;
    } catch (e) {
      workerDead = true;
      return null;
    }
  }

  function syncRun(op, payload) {
    if (op === "outlineScan") return PURE.outlineScan(payload.text);
    if (op === "outline") return PURE.outline(payload.text);
    if (op === "declarations") return PURE.declarations(payload.text);
    if (op === "foldRanges") return PURE.foldRanges(payload.text, payload.syms, payload.tabSize);
    if (op === "indexAll") {
      const sc = PURE.outlineScan(payload.text);
      return {
        syms: sc.syms,
        decls: PURE.declarations(payload.text),
        folds: PURE.foldRanges(payload.text, sc.syms, payload.tabSize),
      };
    }
    return null;
  }

  function hydrateResult(op, payload, res) {
    if (!res) return res;
    if (op === "declarations") res.lineOf = PURE.lineIndex(String(payload.text || ""));
    else if (op === "indexAll" && res.decls) res.decls.lineOf = PURE.lineIndex(String(payload.text || ""));
    return res;
  }

  function indexAsync(op, payload) {
    // the declarations index holds closures, so it is always built here (see workerEntry)
    const w = op === "declarations" ? null : ensureWorker();
    if (!w) return Promise.resolve(syncRun(op, payload));
    return new Promise((resolve, reject) => {
      const id = nextId++;
      inflight.set(id, {
        resolve,
        reject,
        hydrate: (res) => hydrateResult(op, payload, res),
        fallback: () => resolve(syncRun(op, payload)),
      });
      try {
        w.postMessage(Object.assign({ id, op }, payload));
      } catch (e) {
        inflight.delete(id);
        resolve(syncRun(op, payload));
      }
    });
  }

  function disposeWorker() {
    if (worker) { try { worker.terminate(); } catch (e) {} worker = null; }
    if (workerUrl && typeof URL !== "undefined" && URL.revokeObjectURL) {
      try { URL.revokeObjectURL(workerUrl); } catch (e) {}
      workerUrl = null;
    }
    for (const p of inflight.values()) p.fallback();
    inflight.clear();
  }

  const api = Object.assign({ indexAsync, disposeWorker, hasWorker: () => !!ensureWorker() }, PURE);
  const root = typeof window !== "undefined" ? window : globalThis;
  root.KSrcIdeIndex = api;
  if (typeof module === "object" && module.exports) module.exports = api;
})();
