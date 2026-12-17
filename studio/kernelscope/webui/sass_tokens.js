"use strict";
// Canonical SASS guard-predicate and register token regexes and helpers.
(function () {
  const GUARD_RE = /^\s*@!?\S+\s+/;
  const GUARD_PRED_RE = /^\s*@!?U?P\w+\s+/;
  const REG_RE = /\b(UR|UP|R|P)\d+\b/g;
  const REG_ONLY_RE = /^(U?R|U?P)\d+$/;
  const stripGuard = (s) => String(s == null ? "" : s).replace(GUARD_RE, "");
  const stripPredGuard = (s) => String(s == null ? "" : s).replace(GUARD_PRED_RE, "");
  const head = (s) => stripGuard(s).trim().split(/[\s.;,]+/, 1)[0] || "";
  const opcode = (s) => {
    const m = /^\s*(?:@!?U?P\w+\s+)?([A-Z_][A-Z0-9_]*)/.exec(String(s == null ? "" : s));
    return m ? m[1] : "";
  };
  const api = { GUARD_RE, GUARD_PRED_RE, REG_RE, REG_ONLY_RE, stripGuard, stripPredGuard, head, opcode };
  if (typeof window !== "undefined") window.KSassTokens = api;
  if (typeof module === "object" && module.exports) module.exports = api;
})();
