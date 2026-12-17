// The two groupings both instruction lists offer, read from one place so their groups and order agree: the viewer's
// list on the left (app/arch.js) and the atlas's instruction map (atlas/views.js renderMap, which KernelScope's
// atlas pane frames too). It imports nothing from the viewer's page, so the atlas loads it on its own.
//
// NVIDIA category: each instruction's heading in NVIDIA's "Blackwell and Rubin Instruction Set" table, else in the
// table of the arch's own family, else our best fit (categories/best_fit.tsv). The tables are generated into
// nvidia_categories.js by categories/gen_categories.sh. A heading drops its trailing " Instructions"; CATEGORY_ORDER
// is NVIDIA's order, Blackwell's first, and an opcode none of them place goes last.
//
// HW pipeline: each opcode's pipe from GET /api/pipe_classes (server/timing_law.py, the timing resolver over the live
// law), in the words the atlas's timing row uses (atlas/timing.js pipeShown, so fma(heavy) reads fma-heavy). The pipes
// go A-Z, with the opcodes that have none last.
import { BEST_FIT, NVIDIA_TABLES } from './nvidia_categories.js';
import { pipeShown } from '../atlas/timing.js';

const NO_CATEGORY = "Not in NVIDIA's tables";
const NVIDIA_FAMILIES = ['blackwell_rubin', 'hopper', 'ampere_ada', 'turing'];
const shortCategory = heading => heading.replace(/ Instructions$/, '');
const CATEGORY_ORDER = [];
const nvidiaByFamily = {};
for (const family of NVIDIA_FAMILIES) {
  const byOp = nvidiaByFamily[family] = new Map();
  for (const [heading, ops] of Object.entries(NVIDIA_TABLES[family])) {
    const name = shortCategory(heading);
    if (!CATEGORY_ORDER.includes(name)) CATEGORY_ORDER.push(name);
    for (const op of ops.split(' ')) if (!byOp.has(op)) byOp.set(op, name);
  }
}
CATEGORY_ORDER.push(NO_CATEGORY);

function archFamily(arch) {
  const sm = parseInt(String(arch || '').replace(/^sm_/, ''), 10);
  return sm >= 100 ? 'blackwell_rubin' : sm >= 90 ? 'hopper' : sm >= 80 ? 'ampere_ada' : sm >= 75 ? 'turing' : null;
}
function nvidiaCategory(op, arch) {
  const family = archFamily(arch);
  return nvidiaByFamily.blackwell_rubin.get(op) || (family && nvidiaByFamily[family].get(op))
    || (BEST_FIT[op] ? shortCategory(BEST_FIT[op]) : NO_CATEGORY);
}

const NO_PIPE = 'No pipeline class';
// The longest an ask waits, so the first list to ask cannot decide for both: the viewer's own fetchJson gives up then
// (app/core.js FETCH_TIMEOUT_MS), and the atlas's getJSON is handed a signal that aborts then.
const ASK_TIMEOUT_MS = 12000;
// arch -> Map(opcode -> pipe) | {error} | a Promise while asked. Asked once per arch, and only when a reader picks the
// grouping; a failed ask is dropped by forgetFailedPipes, so the next pick asks again.
const pipesByArch = new Map();
// Each settled ask fires 'pipes' here, an Event whose `arch` names the arch, so every list showing HW pipeline draws
// again whichever list asked (a retry from one list, or the other list's ask while this one waits).
const pipesArrived = new EventTarget();
// What is known now: the Map, {error}, 'loading', or undefined when nothing was asked yet.
function pipesNow(arch) {
  const got = pipesByArch.get(arch);
  return got instanceof Promise ? 'loading' : got;
}
// Why an ask failed, in a few words: the refusal's status or its own words (the atlas's getJSON passes a 503's
// reason on), and no browser wording for a timeout, a dropped connection (TypeError) or a reply that is not JSON.
function askFailure(err) {
  if (err && err.status) return `the viewer answered ${err.status}`;
  if (err && err.name === 'TimeoutError') return `the viewer did not answer within ${ASK_TIMEOUT_MS / 1000} s`;
  if (err && err.name === 'SyntaxError') return 'the viewer answered something that is not JSON';
  if (err && err.message && err.name !== 'TypeError') return err.message;
  return 'the viewer did not answer';
}
// Ask for the arch's pipes (once); resolves when the answer, or the reason there is none, is known. `fetchJson` must
// give up within ASK_TIMEOUT_MS, so an ask always settles. An ask whose asker closed (an AbortError, or no reply from
// a fetch whose lifetime ended) learnt nothing, so it is forgotten and the next list to need the pipes asks again.
function askPipes(arch, fetchJson) {
  const got = pipesByArch.get(arch);
  if (got !== undefined) return got instanceof Promise ? got : Promise.resolve();
  const forget = () => { if (pipesByArch.get(arch) === asked) pipesByArch.delete(arch); };
  const asked = fetchJson(`api/pipe_classes?arch=${encodeURIComponent(arch)}`).then(reply => {
    if (reply === undefined) { forget(); return; }
    if (!reply || !reply.ok || !reply.classes || typeof reply.classes !== 'object') {
      pipesByArch.set(arch, { error: String((reply && reply.error) || 'the viewer did not answer') });
      return;
    }
    const pipes = new Map();
    for (const [op, c] of Object.entries(reply.classes)) if (typeof c === 'string' && c) pipes.set(op, pipeShown(c));
    pipesByArch.set(arch, pipes);
  }, err => {
    if (err && err.name === 'AbortError') forget();
    else pipesByArch.set(arch, { error: askFailure(err) });
  }).finally(() => {
    pipesArrived.dispatchEvent(Object.assign(new Event('pipes'), { arch }));
  });
  pipesByArch.set(arch, asked);
  return asked;
}
function forgetFailedPipes(arch) {
  const got = pipesByArch.get(arch);
  if (got && !(got instanceof Promise) && !(got instanceof Map)) pipesByArch.delete(arch);
}
// The note a list shows above its groups while HW pipeline is chosen and its pipes are not there, or ''.
function pipesNote(arch) {
  const got = pipesNow(arch);
  if (got === undefined || got === 'loading') return 'Loading pipeline classes…';
  if (!(got instanceof Map)) return `No pipeline classes for ${arch} (${got.error}): grouped by NVIDIA category.`;
  return '';
}

// One opcode's group under `mode` ('nvidia' | 'pipe'), with `pipes` the arch's Map when mode is 'pipe'.
function groupOf(mode, pipes, op, arch) {
  return mode === 'pipe' && pipes instanceof Map ? pipes.get(op) || NO_PIPE : nvidiaCategory(op, arch);
}
// The order of two groups: NVIDIA's order, or the pipes A-Z with the unclassed last.
function compareGroups(mode, a, b) {
  if (mode === 'pipe') return (a === NO_PIPE) - (b === NO_PIPE) || a.localeCompare(b);
  return CATEGORY_ORDER.indexOf(a) - CATEGORY_ORDER.indexOf(b);
}

export { ASK_TIMEOUT_MS, CATEGORY_ORDER, NO_CATEGORY, NO_PIPE, askPipes, compareGroups, forgetFailedPipes, groupOf,
  nvidiaCategory, pipesArrived, pipesNote, pipesNow };
