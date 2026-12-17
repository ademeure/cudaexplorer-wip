// The Atlas's pipe chip hover says where the pipe label comes from ("pipe from:"), from the
// pipe_provenance that pipes.json ships (basis, from_arch, confirmed), and never a record line.
// Run: node extra-tests/viewer/viewer_js/atlas_pipe_from.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { pipeParts } from '../../../sass-isa/viewer/atlas/timing.js';

const tip = pv => pipeParts({ pipe: 'pipe_fma', pipe_label: 'fma', status: 'measured', pipe_provenance: pv }, 'sm_100a').pipe[0].tip;
assert.match(tip({ basis: 'measured', from_arch: 'sm_100a', assumed: false }), /\npipe from: measured on sm_100a$/);
assert.match(tip({ basis: 'inherited', from_arch: 'sm_103a', assumed: true }), /pipe from: assumed from sm_103a, not measured on this arch$/);
assert.match(tip({ basis: 'identical', from_arch: 'sm_103a', assumed: false, confirmed: true }),
  /pipe from: copied from sm_103a, where the instruction is unchanged \(the copy is confirmed\)$/);
assert.match(tip({ basis: 'unverified', from_arch: null, assumed: true }), /pipe from: measured on no arch$/);
assert.match(tip({ basis: 'undecided', from_arch: 'sm_103a', assumed: true }), /pipe from: assumed from sm_103a, unconfirmed on this arch$/);
assert.ok(!/pipe from/.test(tip(undefined)) && !/pipe from/.test(tip({ basis: 'new-basis' })), 'nothing to say, no line');
assert.ok(!/record:/.test(tip({ basis: 'measured', from_arch: 'sm_100a', record: 'lab/x.json' })), 'never a record');

// Every basis the shipped pipes.json uses has words.
const seen = new Set();
for (const arch of ['sm_75', 'sm_80', 'sm_89', 'sm_90a', 'sm_100a', 'sm_103a', 'sm_120a']) {
  const cat = JSON.parse(readFileSync(new URL(`../../../sass-isa/schemas/${arch}/pipes.json`, import.meta.url)));
  for (const e of Object.values(cat)) if (e && e.pipe_provenance) seen.add(e.pipe_provenance.basis);
}
for (const basis of seen) assert.match(tip({ basis, from_arch: 'sm_103a' }), /\npipe from: \S/, basis);
console.log('atlas_pipe_from ok');
