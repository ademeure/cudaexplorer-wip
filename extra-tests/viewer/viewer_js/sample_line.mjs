// The variant's sample line (sass-isa/viewer/app/modifiers.js colorizedSample): registers renumbered by
// operand position, the guard stripped, placeholders marked and the text escaped; and the Corpus Search
// lead (app/corpus.js searchLeadText), which names only what the corpus carries.
// Run: node extra-tests/viewer/viewer_js/sample_line.mjs
import assert from 'node:assert/strict';

globalThis.window = globalThis;
globalThis.document = { getElementById: () => null, addEventListener() {}, querySelector: () => null,
                        querySelectorAll: () => [], createElement: () => ({ style: {} }) };
globalThis.location = { hash: '', search: '' };
globalThis.localStorage = { getItem: () => null, setItem() {} };
const { colorizedSample } = await import('../../../sass-isa/viewer/app/modifiers.js');
const { searchLeadText } = await import('../../../sass-isa/viewer/app/corpus.js');

assert.equal(colorizedSample({ sample_disasm: '@P0 IMAD.WIDE.U32 R1, R2, R3, R4 ;' }), 'IMAD.WIDE.U32 R0, R1, R2, R3');
assert.equal(colorizedSample({ sample_disasm: '@P0 IADD3 R1, R2, 0x0, RZ ;' }), 'IADD3 R0, R1, 0x2, RZ', 'a zero immediate shows its position');
assert.equal(colorizedSample({ sample_disasm: '@P0 ACQBULK ;' }), 'ACQBULK');
assert.equal(colorizedSample({}), '');
const rsv = colorizedSample({ sample_disasm: '@P0 LDG.E.INVALID7 R1, [R2.64] ;' });
assert.match(rsv, /^LDG\.E\.<span class="tok-rsv" title="[^"]*placeholder[^"]*">INVALID7<\/span> R0, \[R1\.64\]$/);
assert.ok(!/<b>/.test(colorizedSample({ sample_disasm: '@P0 X R1, <b> ;' })), 'the text is escaped');

assert.equal(searchLeadText(5652, 1011),
  'Find a SASS instruction in CUDA kernels and PTX examples. Open a result to compare the code with its machine instructions.');
assert.match(searchLeadText(10, 0), /^Find a SASS instruction in PTX examples\./);
assert.equal(searchLeadText(0, 0), 'Find a SASS instruction in compiled kernels.');
console.log('sample_line ok');
