// The one place the viewer reads a SASS line's guard predicate and its register tokens.

// A leading guard: `@P0`, `@!UP3`, `@!PT`, with any blanks before it.
const SASS_GUARD_PREFIX_RE = /^\s*@!?\S+\s+/;
// A guard anywhere in a line.
const SASS_GUARD_PRED_RE = /@!?U?P(?:T|\d+)/g;
const SASS_REG_RE = /\b(U?R\d+|U?P\d+)\b/g;
const SASS_REG_AND_ZERO_RE = /\b(U?R\d+|U?P\d+|PT|RZ|URZ|UPT)\b/g;
const SASS_REG_KIND_RE = /\b(U?R|U?P)\d+\b/g;
const SASS_REAL_REG_TEST_RE = /^(U?R\d+|U?P\d+)$/;
const SASS_PRED_TEST_RE = /^U?P\d+$/;

function stripSassGuard(text) {
  return String(text || '').replace(SASS_GUARD_PREFIX_RE, '');
}

// The mnemonic with its modifiers (`IMAD.WIDE`).
function sassHead(text) {
  return stripSassGuard(text).trim().split(/\s+/, 1)[0] || '';
}

// The mnemonic alone (`IMAD`).
function sassMnemonic(text) {
  return sassHead(text).split('.')[0];
}

export { SASS_GUARD_PRED_RE, SASS_GUARD_PREFIX_RE, SASS_PRED_TEST_RE, SASS_REAL_REG_TEST_RE, SASS_REG_AND_ZERO_RE, SASS_REG_KIND_RE,
  SASS_REG_RE, sassHead, sassMnemonic, stripSassGuard };
