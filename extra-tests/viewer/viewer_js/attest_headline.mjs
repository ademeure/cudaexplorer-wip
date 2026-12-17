// attestHeadline (sass-isa/viewer/app/arch.js), the corpus audit headline on the About page and in the
// architecture picker. It must never round a short arch up to 100%, never promote a routed-only count to
// text agreement, and never turn an absent attestation into zero.
// Run: node extra-tests/viewer/viewer_js/attest_headline.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const source = readFileSync(new URL('../../../sass-isa/viewer/app/arch.js', import.meta.url), 'utf8');
const body = source.match(/^function attestHeadline\([\s\S]*?^}$/m);
assert.ok(body, 'arch.js defines attestHeadline');
const sandbox = { Number, Math, String };
vm.createContext(sandbox);
vm.runInContext(`
  const state = { arch: 'sm_103a', archList: [], publicInstall: false };
  const displayArch = arch => arch;
  const archEntry = arch => state.archList.find(a => a.arch === arch) || null;
  ${body[0]}
  function setArchList(list, publicInstall = false) { state.archList = list; state.publicInstall = publicInstall; }
`, sandbox);
const { attestHeadline, setArchList } = sandbox;
const entry = (arch, attestation) => ({ arch, attestation });

// One row short: 15,647,537 of 15,647,538 is 99.9999936%, which toFixed(4) rounds to 100.0000.
setArchList([entry('sm_103a', { rows_total: 15647538, rows_decoded: 15647537, rows_undecoded: 1,
  complete: false, pct: 99.9999, source_class: 'real-native' })]);
{
  const h = attestHeadline('sm_103a');
  assert.equal(h.text, '99.9999%');
  assert.equal(h.complete, false);
  assert.equal(h.short, 1);
  assert.match(h.tip, /1 row (short|differ)/);
  assert.match(h.tip, /REAL-COMPILER/);
}

// The strict basis counts rows_agree, and a row nvdisasm itself refuses is named.
setArchList([entry('sm_103a', { rows_total: 15647538, rows_decoded: 15647537, rows_agree: 15647538,
  rows_undecoded: 0, rows_refused_agreed: 1, basis: 'identical', complete: true, pct: 100,
  source_class: 'real-native' })]);
{
  const h = attestHeadline('sm_103a');
  assert.equal(h.text, '100%');
  assert.equal(h.strict, true);
  assert.equal(h.cls, 'ok');
  assert.match(h.tip, /15,647,538 of 15,647,538/);
  assert.match(h.tip, /decode identically/);
  assert.match(h.tip, /1 row nvdisasm itself refuses/);
}

// No basis, or basis routed, is the weaker claim.
for (const basis of [undefined, 'routed']) {
  setArchList([entry('sm_89', { rows_total: 100, rows_decoded: 100, rows_agree: 100, basis,
    complete: true, pct: 100, source_class: 'real-native' })]);
  const h = attestHeadline('sm_89');
  assert.equal(h.strict, false);
  assert.doesNotMatch(h.tip, /decode identically/);
  assert.match(h.tip, /ROUTED count only/);
}

// complete:false never prints 100, whatever the percentage says.
for (const pct of [100, 100.0001, 99.99999, 99.999999999]) {
  setArchList([entry('sm_103a', { rows_total: 1000000, rows_decoded: 999999, rows_undecoded: 1,
    complete: false, pct, source_class: 'real-native' })]);
  assert.equal(attestHeadline('sm_103a').text, '99.9999%', `pct ${pct}`);
}

// Absent, withheld or malformed is no claim, never zero; so is a public install.
for (const att of [null, undefined, {}, { pct: 'nope' }, { rows_total: 5, rows_decoded: 5, complete: true }]) {
  setArchList([entry('sm_103a', att)]);
  assert.equal(attestHeadline('sm_103a'), null, JSON.stringify(att));
}
setArchList([]);
assert.equal(attestHeadline('sm_103a'), null);
setArchList([entry('sm_103a', { rows_total: 1, rows_decoded: 1, complete: true, pct: 100 })], true);
assert.equal(attestHeadline('sm_103a'), null, 'a public install shows no headline');

// A source that is not real-native is flagged as not compiler evidence.
setArchList([entry('sm_89', { rows_total: 100, rows_decoded: 100, rows_undecoded: 0, complete: true,
  pct: 100, source_class: 'unsafe' })]);
assert.match(attestHeadline('sm_89').tip, /NOT real-compiler/);

console.log('attest_headline: ok');
