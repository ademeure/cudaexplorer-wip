"use strict";
// Browser copy of kerneltools.vsass's register-name grammar. test_vsass_classes.py
// checks the table, aliases and token boundary against the Python owner.
(function (root) {
  const VREG_CLASSES = [["V", "R", 1], ["E", "R", 1], ["O", "R", 1], ["D", "R", 2], ["Q", "R", 4], ["X", "R", 8],
    ["UV", "UR", 1], ["UD", "UR", 2], ["UQ", "UR", 4], ["UX", "UR", 8]];
  const VREG_ALIASES = {EV:"E", OV:"O", DV:"D", QV:"Q", XV:"X", UDV:"UD", UQV:"UQ", UXV:"UX"};
  const VPRED_CLASSES = ["VP", "UVP"];
  // A token after a dot is a modifier, including .E8, .D4 and .X4.
  const TOKEN_START = "(?<![\\w$.])";
  // A register's name, written where its number goes (vsass.REG_NAME): Q_b_slice, V-tmp, Dtangent.
  const NAME_CHAR = "(?:[A-Za-z0-9_]|-(?![0-9]))";
  const REG_NAME = "(?:[a-z_]|-(?![0-9]))" + NAME_CHAR + "*(?!" + NAME_CHAR + ")";
  const alt = names => names.slice().sort((a,b) => b.length-a.length || (a < b ? -1 : a > b ? 1 : 0)).join("|");
  const spellings = name => [name, ...Object.keys(VREG_ALIASES).filter(old => VREG_ALIASES[old] === name)];
  const VREG_ALT = alt(VREG_CLASSES.flatMap(c => spellings(c[0])));
  const VIRTUAL_ALT = alt(VREG_CLASSES.flatMap(c => spellings(c[0])).concat(VPRED_CLASSES));
  const GROUP_ALT = alt(VREG_CLASSES.filter(c => c[2] > 1).flatMap(c => spellings(c[0])));
  const token = new RegExp(TOKEN_START + "(" + VREG_ALT + ")(\\d+)\\b", "g");
  const canonicalToken = text => String(text).replace(token, (_, cls, n) => (VREG_ALIASES[cls] || cls) + n);
  // The virtual register that column `col` of `line` is in, {start, end, cls, named}, or null. For the editors' hover
  // help. A name is no register where the assembler reads something else (vsass.name_blocked, _NO_NAME_LINE_RE):
  // after `#`, a backtick or `(`, after a `!` unless it is a predicate's, and on a directive, `#` or label line.
  const anyReg = new RegExp(TOKEN_START + "(" + VIRTUAL_ALT + ")(?:(\\d+)\\b|" + REG_NAME + ")", "g");
  function regAt(line, col) {
    const cut = line.indexOf("//");
    if (cut >= 0 && col >= cut) return null;               // a comment names no register
    for (const m of String(line).matchAll(anyReg)) {
      const end = m.index + m[0].length;
      if (col < m.index || col >= end) continue;
      const before = line[m.index - 1] || "", named = m[2] === undefined;
      if (named && ((before && "#`(".includes(before)) || (before === "!" && !VPRED_CLASSES.includes(m[1]))
                    || /^\s*(?:\.|#|[^\s:]+:)/.test(line))) return null;
      return {start: m.index, end, cls: VREG_ALIASES[m[1]] || m[1], named};
    }
    return null;
  }
  // Whether a line of `text` defines the word that starts at `reg` of `line` as a label, maybe after an origin tag:
  // a label's name stays a label wherever the text writes it (vsass.text_labels), so `BRA Done` and `BRA Done.next`
  // name no register D. The word is the whole dotted one, as the assembler reads it.
  function isLabel(text, line, reg) {
    const word = line.slice(reg.start).match(/^[\w.$]*/)[0].replace(/[.$]/g, "\\$&");
    return new RegExp("^\\s*(?:\\[[^\\]\\n]*\\]\\s*)?" + word + ":", "m").test(text);
  }
  const api = {VREG_CLASSES, VREG_ALIASES, VPRED_CLASSES, TOKEN_START, REG_NAME, VREG_ALT, VIRTUAL_ALT, GROUP_ALT,
    alt, spellings, canonicalToken, regAt, isLabel};
  root.VregNames = api;
  if (typeof module === "object" && module.exports) module.exports = api;
})(globalThis);
