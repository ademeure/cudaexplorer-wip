// The atlas half of tools/atlas_compose_sweep.py: every pick the atlas page
// offers, applied to a line it read, and the line it would hand its host
// (atlas-embed@1 `state.line`). It drives viewer/atlas.js's own code
// (Atlas.prototype: applyRouteState, derive, pin, pinOperand, selectForm,
// selectCombo, composed) without a page, so the sweep judges what the page
// does, not a copy of it.
//
//   node tools/atlas_compose_sweep.mjs < jobs.jsonl > lines.jsonl
//
// A job line: {doc: atlas-op@1, items: [{text, r: atlas-resolve@1}]}.
// An output line per item: {text, op, lines: [{picks, head, form, decl,
// line, filled, dropped, unfinished, written, ops, reads, kinds, checkable,
// ask, repairs, check}]}, one
// entry per distinct line (the picks that led to it are listed); `lines` is
// empty when the answer has no target on this document. `checkable`, `ask`
// and `repairs` are the page's check (Atlas.checkPlan): whether it asks the
// viewer's assembler, the line it asks about, and the lines it tries when
// that fails.
import { createRequire } from 'node:module';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath, pathToFileURL } from 'node:url';

// ATLAS_SWEEP_VIEWER: another copy of viewer/ (atlas.js, inline_copy.js) to
// judge, such as the one before a change
// (ATLAS_SWEEP_ECHO: the echo pass, below, always reads this tree's atlas.js)
const ECHO = !!process.env.ATLAS_SWEEP_ECHO;
const VIEWER = process.env.ATLAS_SWEEP_VIEWER && !ECHO ? pathToFileURL(path.resolve(process.env.ATLAS_SWEEP_VIEWER) + '/').href
  : new URL('../viewer/', import.meta.url).href;
const { _internals: T, parseRoute } = await import(VIEWER + 'atlas.js');
const IC = createRequire(import.meta.url)(fileURLToPath(VIEWER + 'inline_copy.js'));
globalThis.InlineCopy = IC;
// ATLAS_SWEEP_UNSAFE: the page with its "never rewrite the reader" repair
// guard off (repairLines.unsafe), the sweep's positive control
if (process.env.ATLAS_SWEEP_UNSAFE && T.repairLines) T.repairLines.unsafe = true;

// An Atlas with no page: the fields its pick and derive paths read, and an
// update() that only derives (the page's would render).
function atlasFor(doc) {
  const a = Object.create(T.Atlas.prototype);
  Object.assign(a, {
    opts: { embed: true }, arch: doc.arch, op: doc.mnemonic, doc, sizingPref: 'all', sizing: 'all',
    ptxMode: null, navSeq: 0, readSeq: 0, reading: 0, jumpSeq: 0, regsMode: 'binders', copyStyle: 'line',
    readLine: null, readError: null, _comp: null,
    // the reader's own typed operands, guard and flipped word: none in a sweep
    edits: new Map(), guardEdit: null, flip: null, words: new Map(), pageSeq: 0,
  });
  a.prepare(doc);
  a.update = function () { this.derive(); };
  return a;
}
const STATE = ['sel', 'formSel', 'sizing', 'ptxPin', 'ptxHead'];
const snap = a => ({ pins: new Map(a.pins), opPins: new Map(a.opPins), omSel: new Map(a.omSel),
  ...Object.fromEntries(STATE.map(k => [k, a[k]])) });
function restore(a, s) {
  a.pins = new Map(s.pins);
  a.opPins = new Map(s.opPins);
  a.omSel = new Map(s.omSel);
  for (const k of STATE) a[k] = s[k];
  a.derive();
}
// A grid cell's click (renderGrid): both of its values pinned.
function gridCell(a, ra, x, ca, y, declOnly) {
  a.pins.delete(ra); a.pins.delete(ca);
  a.pins.set(ra, x); a.pins.set(ca, y);
  if (declOnly) a.hyp = true;
  a.sel = null;
  a.relaxPins(ca);
  a.update();
}
// Every pick the page offers from where the read line opened it.
function picksOf(a) {
  const d = a.doc, out = [['open', () => {}]];
  for (const f of d.forms) out.push([`form ${f.vk}`, x => x.selectForm(f.id)]);
  for (const s of d.slots) for (const k of s.kinds) out.push([`slot ${s.label}=${k.kind}`, x => x.pinOperand(s.label, k.kind)]);
  d.axes.forEach((ax, j) => {
    if (!(a.hyp || a.seenVar[j])) return;
    for (const v of ax.values) out.push([`mod x${j}=${v.tok || 'none'}`, x => x.pin(j, v.tok)]);
  });
  for (const c of a.act.slice(0, 60)) out.push([`combo ${c.head}`, x => x.selectCombo(c.id)]);
  // the grid's cells on its default axes (the two with the most values)
  const vis = d.axes.map((_, j) => j).filter(j => a.hyp || a.seenVar[j]);
  if (vis.length >= 2) {
    const pool = a.pool().filter(c => c.formIds.some(f => a.F.has(f)));
    const distinct = j => new Set(pool.map(c => c.vals[j])).size;
    const [ra, ca] = [...vis].sort((p, q) => distinct(q) - distinct(p) || p - q).slice(0, 2).sort((p, q) => p - q);
    const cells = new Map();
    for (const c of pool) {
      const k = c.vals[ra] + '\u0000' + c.vals[ca];
      const e = cells.get(k) || { x: c.vals[ra], y: c.vals[ca], n: 0 };
      if (!c.decl) e.n++;
      cells.set(k, e);
    }
    for (const e of [...cells.values()].slice(0, 80)) {
      out.push([`grid x${ra}=${e.x || 'none'},x${ca}=${e.y || 'none'}`, x => gridCell(x, ra, e.x, ca, e.y, !e.n)]);
    }
  }
  return out;
}

function sweepItem(a, item) {
  const r = item.r, t = r && r.target;
  if (!t || t.op !== a.doc.mnemonic) return [];
  const st = parseRoute(r.route);
  if (st.op !== a.doc.mnemonic) return [];
  a.applyRouteState(st);
  a.derive();
  a.readLine = { r, text: item.text, context: 'listing', origin: null, host: T.hostOf(r, 'listing'), shown: true,
    ops: new Set([t.op, ...(r.alternatives || []).map(x => x.op)].filter(Boolean)) };
  a._comp = null;
  const open = snap(a);
  const byLine = new Map();
  for (const [name, act] of picksOf(a)) {
    restore(a, open);
    try { act(a); } catch (e) { byLine.set('!' + name, { picks: [name], error: String(e && e.stack || e) }); continue; }
    const comp = a.composed();
    if (!comp || !a.cur || !a.form) continue;
    const key = comp.line;
    const seen = byLine.get(key);
    if (seen) { seen.picks.push(name); continue; }
    const { bySlot, operands, ev, check, readSlots, ...rest } = comp;
    const out = { picks: [name], head: a.cur.head, form: a.form.vk, decl: !!a.cur.decl, ...rest,
      // what the reader wrote per slot, and what the line holds there (the
      // sweep checks no ready line means other than what was written)
      written: Object.fromEntries(a.readLine.host.slots.map(x => [x.slot, x.text])),
      ops: operands.map(x => [x.slot, x.text, x.from]),
      reads: comp.readSlots || a.form.operands.filter(o => !o.never && o.dir !== 'w').map(o => o.label),
      kinds: Object.fromEntries(a.form.operands.filter(o => !o.never).map(o => [o.label, o.kind])),
      // the page reads the assembler's own spelling back (echoDiff)
      echoAware: typeof T.echoDiff === 'function' };
    // the page's check (Atlas.checkPlan): the line it asks its viewer about
    // (an unfinished line with a value to try in each placeholder) and the
    // repairs it tries when that fails
    if (typeof a.checkPlan === 'function') {
      const plan = a.checkPlan();
      out.checkable = !!plan;
      out.ask = plan ? plan.line : null;
      out.repairs = plan ? plan.repairs : [];
      out.check = check || null;
    }
    byLine.set(key, out);
  }
  a.readLine = null;
  return [...byLine.values()];
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
if (ECHO) {
  // The echo pass: per line that assembled, {id, slots: {slot: text} (the
  // composition's), canonical, kinds: {slot: kind} in print order, reads:
  // [slot]} -> {id, added, moved, fits, extra, hand, otherwise}: what the
  // assembler's spelling puts in or reads otherwise (this tree's
  // Atlas.echoDiff), and what the page does with it (Atlas.settled): the
  // slots it hands back, or that the line does not stand as composed.
  for await (const raw of rl) {
    if (!raw.trim()) continue;
    const r = JSON.parse(raw);
    const form = { operands: Object.entries(r.kinds || {}).map(([label, kind]) => ({ label, kind, never: false })) };
    const d = T.echoDiff(r.slots || {}, r.canonical, form, IC);
    const reads = new Set(r.reads || []);
    const hand = d.added.filter(x => reads.has(x.slot) || d.moved.length).map(x => x.slot);
    const otherwise = !hand.length && !!(d.moved.length || (!d.fits && d.extra));
    process.stdout.write(JSON.stringify({ id: r.id, ...d, hand, otherwise }) + '\n');
  }
  process.exit(0);
}
for await (const raw of rl) {
  if (!raw.trim()) continue;
  const job = JSON.parse(raw);
  const a = atlasFor(job.doc);
  for (const item of job.items) {
    let lines;
    try { lines = sweepItem(a, item); } catch (e) { lines = [{ picks: ['open'], error: String(e && e.stack || e) }]; }
    process.stdout.write(JSON.stringify({ text: item.text, op: job.doc.mnemonic, lines }) + '\n');
  }
}
