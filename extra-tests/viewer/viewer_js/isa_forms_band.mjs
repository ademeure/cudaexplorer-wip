// The ISA search's form-search band (sass-isa/viewer/app/isa.js updateIsaFormsBand): it keeps an answer only for the
// same query on the same architecture. Clearing the field and typing the same query again offers the search again,
// and another architecture never keeps the last one's answer.
// Run: node extra-tests/viewer/viewer_js/isa_forms_band.mjs
import assert from 'node:assert/strict';

// a stand-in for the browser: an element is its HTML, and a child it asks for exists while that HTML names its id
function el(id) {
  let html = '';
  return {
    id, dataset: {}, handlers: {}, checked: false, kids: {},
    get innerHTML() { return html; },
    set innerHTML(h) { html = h; this.kids = {}; },
    querySelector(sel) {
      const kid = sel.slice(1);
      return html.includes(`id="${kid}"`) ? (this.kids[kid] ||= el(kid)) : null;
    },
  };
}
const band = el('isaFormsBand');
globalThis.window = globalThis;
globalThis.document = { getElementById: (id) => (id === 'isaFormsBand' ? band : null), addEventListener() {},
                        querySelector: () => null, querySelectorAll: () => [] };
globalThis.location = { hash: '', search: '' };
globalThis.localStorage = { getItem: () => null, setItem() {} };

const { bindViewerLifetime, state } = await import('../../../sass-isa/viewer/app/core.js');
const { updateIsaFormsBand } = await import('../../../sass-isa/viewer/app/isa.js');
const asked = [];
bindViewerLifetime({ alive: true, guard: (f) => f, listen: (e, ev, fn) => { e.handlers[ev] = fn; },
                     fetch: async (url) => { asked.push(url); return { status: 404 }; } });

const offered = () => !!band.querySelector('#isaFormsGo');
const answer = () => band.querySelector('#isaFormsOut')?.innerHTML || '';
async function search() { await band.querySelector('#isaFormsGo').handlers.click(); }

state.arch = 'sm_100a';
updateIsaFormsBand('FFMA');
assert.ok(offered());
await search();
assert.match(answer(), /--arch sm_100a/);

// clear the field, then paste the same query: the search is offered again
updateIsaFormsBand('');
assert.equal(band.innerHTML, '');
updateIsaFormsBand('FFMA');
assert.ok(offered(), 'the form search control disappeared');

// the same query on another architecture: no answer of the last one stays
await search();
state.arch = 'sm_120a';
updateIsaFormsBand('FFMA');
assert.ok(offered() && !/sm_100a/.test(answer()), 'the old architecture\'s answer stayed: ' + answer());
await search();
assert.match(asked.at(-1), /arch=sm_120a/);
assert.match(answer(), /--arch sm_120a/);

// the same query on the same architecture keeps its answer, as before
updateIsaFormsBand('FFMA');
assert.match(answer(), /--arch sm_120a/);
console.log('isa_forms_band: ok');
