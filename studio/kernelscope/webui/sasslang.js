"use strict";
// The one SASS Monarch rule set, shared by the SASS editor (sasseditor.js, kernelscope-sass) and the CUDA source pane
// (srcview.js), which colours inline __sass__ bodies. Must load before both. Extra states, not a Monaco embedded region:
// nextEmbedded ends the region at the first `}` on the line, even inside {S1 W- R- B-} or {0,1}. Rule order is
// load-bearing. Runs in a browser (window.SassLang) and under node.

(function () {
  // Not \.\d+: [$address.64+0x8] is an address width, so one part digit only.
  // An array element's index, $v[3] (docs/INLINE_SASS.md §26), and an _x128 array's groups, $v.q2 and $v.d5.
  const IDX = "(?:\\[(?:0[xX][0-9a-fA-F]+|[0-9]+)\\])?";
  const SUB = "(?:\\.(?:lo|hi|d(?:[xyzw]|[0-9]+)|q[0-9]+|[xyzw]|[0-7](?![0-9])))?";
  const BIND = "\\$[A-Za-z_]\\w*" + IDX + SUB;      // $x, $x.3, $w.lo, $v.d1, $v[3].y
  const LAST = "![A-Za-z_]\\w*" + IDX + SUB;        // !x, !x.0, !v[3]  (last use, frees it)
  // A binder role, in_64(, out_x128( or in_128_array( (the lookahead keeps a plain identifier `in` a name)
  const ROLE = "\\b(?:inout|in|out)(?:_(?:32|64|128|2x32|4x32|2x128|x128))?(?:_array)?(?=\\s*\\()";
  // The table is vsass.VREG_CLASSES (src/lineinfo_split/vsass.py); tests/test_vsass_classes.py holds this copy to it.
  const Names = globalThis.VregNames || require("./vreg_names.js");
  const {VREG_CLASSES, VPRED_CLASSES, TOKEN_START} = Names;
  const VIRTUAL = Names.VIRTUAL_ALT;
  const INTERP = Names.alt(VREG_CLASSES.flatMap(c => Names.spellings(c[0])).concat(VPRED_CLASSES, ["UR", "UP", "R", "P"]));
  const GROUP = Names.GROUP_ALT;
  const MEMBER = "\\.(?:lo|hi|d[0-3xyzw]|q[01]|[xyzw]|[0-7])(?!\\w)";

  // Fresh per call: Monarch compiles the tables it is given, and two languages must never share one.
  function coreRules() {
    return [
      [/\/\/.*$/, "comment"],
      [/\/\*/, "comment", "@comment"],
      // The control span (docs/SASS_EDIT.md "Control spans") is its own token so it reads as scheduling state.
      [/(^\s*\[(?:0x[0-9a-fA-F]+|NEW)\])(\s*)(\{[^{}]*\})/,
        ["meta.address", "", "meta.ctrl"]],
      [/^\s*\[(?:0x[0-9a-fA-F]+|NEW)\]/, "meta.address"],
      [/^\s*[.$A-Za-z_][\w.$]*:/, "type.label"],
      [/@!?U?P(?:T|\d+)\b/, "register.predicate"],
      // vsass (docs/VSASS.md).
      [new RegExp(TOKEN_START + "(?:" + GROUP + ")(?:\\d+\\b|\\{[^{}]*\\})" + MEMBER), "register.virtual"],
      [new RegExp(TOKEN_START + "(?:" + VIRTUAL + ")\\d+\\b"), "register.virtual"],
      [new RegExp(TOKEN_START + "(?:" + INTERP + ")\\{[^{}]*\\}"),
        "register.virtual"],
      // A named register (docs/VSASS.md "Names"): Q_b_slice.y, V-tmp, VPdone. After the numbered rules, and after two
      // rules that keep what is no name plain: a plan define (#Dsize), and a lowercase word, so that no name starts in
      // the middle of one (Monarch tries every rule again at each character that no rule took).
      [/#[A-Za-z_]\w*/, ""],
      [/[a-z_]\w*/, ""],
      [new RegExp(TOKEN_START + "(?:(?:" + GROUP + ")" + Names.REG_NAME + "(?:" + MEMBER + ")?|(?:" + VIRTUAL + ")"
                  + Names.REG_NAME + ")"), "register.virtual"],
      [/^\s*\.(?:set|repeat|endrepeat|vreg|pressure|precise)\b.*$/,
        "keyword.directive"],
      [/;\s*\{[^{}]*\}\s*$/, "keyword.directive"],
      [/\bUR(?:Z|\d+)\b/, "register.uniform"],
      [/\bR(?:Z|\d+)\b/, "register.gpr"],
      [/\bU?P(?:T|\d+)\b/, "register.predicate"],
      [/\b(?:SR|S2R|CS2R)_[A-Z0-9_]+\b|\bSR_[A-Z0-9_]+\b/,
        "register.special"],
      [/\b(?:B|SB|DB)(?:Z|\d+)\b/, "register.special"],
      [/\b(?:0x[0-9a-fA-F]+|0b[01]+|\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\b/,
        "number"],
      [/`?\(\.?[.$A-Za-z_][\w.$]*\)/, "type.label"],
      [/\.[A-Za-z][A-Za-z0-9_]*/, "attribute"],
      [/\b[A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*/, "keyword.opcode"],
      [/[;,]/, "delimiter"],
    ];
  }

  // The block-comment state the rules above jump into.
  function commentRules() {
    return [
      [/[^/*]+/, "comment"],
      [/\*\//, "comment", "@pop"],
      [/[/*]/, "comment"],
    ];
  }

  // Before the core rules, and the span rule before every `{` rule, or a span opens an operand-group state.
  function inlineExtraRules() {
    return [
      // inline_sass/syntax.py _directive_row. First, or .mark reads as an attribute.
      [/^(\s*\.(?:mark|begin|end))(\s+)("[^"]*"?|[A-Za-z_]\w*)/,
        ["keyword.directive", "", "string.mark"]],
      [/^\s*\.(?:mark|begin|end)\b/, "keyword.directive"],
      // The engine's own span test (_is_span_candidate): every token a span field, at least one the mandatory S<n> (or
      // S-, a scoreboards-only span), which keeps operand lists like {R14, R15} out.
      [/\{\s*!?\s*(?:[YyWwRrBb][-0-9,]*\s*)*[Ss](?:\d+\b|-(?=[\s}]))(?:\s*[SsYyWwRrBb][-0-9,]*)*\s*\}/,
        "meta.ctrl"],
      // Must beat the .attribute and opcode rules.
      [/\bdesc\[AUTO\]/, "keyword.directive"],
      [/\bdesc(?=\[)/, "keyword.directive"],
      // A negated virtual predicate guard, @!VPdone, is a register, not a last use. A bare !VPtr stays a last use:
      // it may be a binder's, and a binder's name comes first (inline_sass/syntax.py).
      [new RegExp("(@!)((?:" + Names.alt(VPRED_CLASSES) + ")(?:\\d+\\b|" + Names.REG_NAME + "))"), ["", "register.virtual"]],
      [new RegExp(LAST), "variable.bindlast"],
      [new RegExp(BIND), "variable.bind"],
    ];
  }

  function inlineRules() { return inlineExtraRules().concat(coreRules()); }

  function sassLanguage() {
    return { defaultToken: "", tokenizer: { root: coreRules(), comment: commentRules() } };
  }

  // In place, on srcview.js's copy of Monaco's cpp grammar. switchTo keeps one stack frame per block, so the closing `}`
  // returns to root without unwinding an older frame.
  function extendCuda(cuda) {
    if (!cuda || !cuda.tokenizer || !cuda.tokenizer.root) {
      throw new Error("SassLang.extendCuda: no CUDA Monarch table to extend. "
                      + "Pass the object srcview.js built from window.__cppLang.");
    }
    if (cuda.tokenizer.sassbody) return cuda;      // already extended
    // __sass__ inside a comment or string is already in that state, where this rule does not exist.
    cuda.tokenizer.root.unshift(
      [/\b__sass__\b/, { token: "keyword.cuda", next: "@sassbinders" }]);
    // The binder list reads like a block's but both bodies are C++, so the brace returns to root.
    cuda.tokenizer.root.unshift(
      [/\b__trace_diff__\b/, { token: "keyword.cuda", next: "@diffbinders" }]);
    // `__trace__(x, y)` is a call, not a block: one keyword, no state.
    cuda.tokenizer.root.unshift([/\b__trace__\b/, "keyword.cuda"]);
    // `__mark__("name");`: a Timeline mark, erased before nvcc (zero cost)
    cuda.tokenizer.root.unshift([/\b__mark__\b/, "keyword.cuda"]);
    cuda.tokenizer.diffbinders = [
      [new RegExp(ROLE), "type.cuda"],
      [/\{/, { token: "delimiter.sassblock", next: "@pop" }],
      [/;/, { token: "delimiter", next: "@pop" }],
      { include: "root" },                        // the C++ in `in(x)`
    ];
    cuda.tokenizer.sassbinders = [
      [new RegExp(ROLE), "type.cuda"],
      [/\b(?:sched|fence)(?=\s*[(,)])/, "keyword.cuda"],
      [/\{/, { token: "delimiter.sassblock", switchTo: "@sassbody" }],
      // Half-typed text: leave, so the rest of the file still reads as C++.
      [/;/, { token: "delimiter", next: "@pop" }],
      { include: "root" },                        // the C++ in `in(x = a[i])`
    ];
    cuda.tokenizer.sassbody = [
      // Must be first: a lone `}` closes the block.
      [/\}/, { token: "delimiter.sassblock", next: "@pop" }],
      // inline_sass/conditionals.py. The condition is C++; a `}` still closes the block while the line is being typed
      [/^\s*#\s*(?:if|ifdef|ifndef|elif|else|endif)\b(?:(?!\/\/)[^}])*/, "keyword.directive"],
    ].concat(inlineRules(), [
      // Its own state, so its `}` closes it, not the block. The closing `}` must be on the same line: an unclosed `{` opening
      // a state would let the block's `}` close the group and turn the rest of the file into SASS.
      [/\{(?=[^{}]*\})/, { token: "delimiter", next: "@sassbrace" }],
      // Colour it, change no state; Monarch re-tokenizes as you type.
      [/\{/, "delimiter"],
    ]);
    cuda.tokenizer.sassbrace = [
      [/\}/, { token: "delimiter", next: "@pop" }],
    ].concat(inlineRules());
    return cuda;
  }

  const API = {
    coreRules, commentRules, inlineExtraRules, inlineRules,
    sassLanguage, extendCuda,
    RE: { IDX, SUB, BIND, LAST, ROLE },
  };
  if (typeof window !== "undefined") window.SassLang = API;
  if (typeof module === "object" && module.exports) module.exports = API;
})();
