// Read the actual Atlas composition after an opcode-only inline resolve.
import { createRequire } from 'node:module';
import readline from 'node:readline';
import { _internals as T, parseRoute } from '../viewer/atlas.js';
globalThis.InlineCopy = createRequire(import.meta.url)('../viewer/inline_copy.js');
for await (const raw of readline.createInterface({ input: process.stdin })) {
  const { doc, results } = JSON.parse(raw);
  const a = Object.create(T.Atlas.prototype);
  Object.assign(a, { opts: { embed: true }, doc, arch: doc.arch, op: doc.mnemonic,
    sizingPref: 'all', sizing: 'all', edits: new Map(), guardEdit: null, words: new Map(),
    flip: null, regsMode: 'literal', readLine: null, _comp: null });
  a.prepare(doc);
  for (const r of results) {
    a.applyRouteState(parseRoute(r.route));
    a.derive();
    a.readLine = { r, context: 'inline', host: T.hostOf(r, 'inline'), ops: new Set([r.target.op]) };
    a._comp = null;
    const c = a.composed();
    process.stdout.write(JSON.stringify({ head: r.input, line: c.line, unfinished: c.unfinished,
      form: a.form.vk, defaults: r.target.defaults || [], error: r.target.defaults_error || null }) + '\n');
  }
}
