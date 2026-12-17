// The Timing law page's pure logic (sass-isa/viewer/timing_law.js): the hash parts
// (tla: top: tst: tcl:) both ways, what an opcode or a path query matches,
// the class-wide toggle, the status chips' filter, the holds line and the evidence cells.
// Run: node extra-tests/viewer/viewer_js/timing_law.mjs
import assert from 'node:assert/strict';
import { _internals as T, isTimingPart } from '../../../sass-isa/viewer/timing_law.js';

// ---- the hash
{
  const st = T.parseParts(['arch:sm_120a', 'view:timing', 'tla:sm_120a', 'top:LDGSTS', 'tst:measured,inferred,bogus', 'tcl:1']);
  assert.deepEqual(st, { arch: 'sm_120a', op: 'LDGSTS', statuses: ['measured', 'inferred'], cls: true });
  // written in the status order, whatever order they were picked in; a '/' cannot split the address
  assert.deepEqual(T.hashParts({ arch: 'sm_103a', op: 'a/b', statuses: ['unknown', 'CONFIRMED'], cls: false }),
    ['tla:sm_103a', 'top:a%20b', 'tst:CONFIRMED,unknown']);
  assert.deepEqual(T.hashParts({ arch: null, op: '  ', statuses: [], cls: false }), []);
  // round trip (the hash is decoded before it is split)
  const back = T.parseParts(T.hashParts(st).map(decodeURIComponent));
  assert.deepEqual(back, st);
  assert.deepEqual(T.parseParts([]), { arch: null, op: '', statuses: [], cls: false }, 'absence clears');
  assert.ok(isTimingPart('tla:sm_120a') && isTimingPart('tst:') && !isTimingPart('top') && !isTimingPart('t:x'));
}

// ---- matching an opcode
{
  assert.ok(T.opMatches(['LDGSTS'], 'ldgsts'), 'case does not matter');
  assert.ok(T.opMatches(['LDGSTS.64'], 'LDGSTS'), 'a form of the root');
  assert.ok(T.opMatches(['LDGSTS'], 'LDGSTS.E.BYPASS'), 'a query more specific than the key');
  assert.ok(!T.opMatches(['LDG'], 'LDGSTS') && !T.opMatches(['LDGSTS'], 'LDG'), 'another root');
  assert.ok(T.opMatches(['U*', 'CS2UR'], 'UIADD3'), 'a wildcard form');
  assert.ok(T.opMatches(['LDG.64'], 'LDG.E.64') && T.opMatches(['LDG.128'], 'ldg.e.128'),
            'the address-width token .E is not in the keys');
  assert.ok(!T.opMatches(['LDG.64'], 'LDG.E.128') && !T.opMatches(['LDG.128'], 'LDG.E.64'),
            'the width still decides');
  assert.ok(T.opMatches(['LDG.E.64*'], 'LDG.E.64') && T.opMatches(['LDG.64*'], 'LDG.E.64')
            && T.opMatches(['U*'], 'UIADD3'), 'a wildcard row keeps matching');
  assert.ok(!T.opMatches(['UTMA*'], 'UIADD3'));
  assert.ok(T.opMatches([], ''), 'no query: everything');
}

// ---- matching a path, at word boundaries
{
  assert.ok(T.pathMatches('release.values.LDG', null, 'LDG'));
  assert.ok(T.pathMatches('release.values.LDG.64', null, 'LDG'));
  assert.ok(T.pathMatches('forward.lsu_pairs.IADD3|LDG|address', null, 'LDG'));
  assert.ok(!T.pathMatches('release.read_values.LDGSTS', null, 'LDG'), 'not inside another name');
  assert.ok(T.pathMatches('predicate.guard_readers.VOTE', null, 'guard'));
  assert.ok(T.pathMatches('forward.lsu_pairs.FADD|LDS|address', null, 'lsu_pairs'));
  assert.ok(T.pathMatches('pipe_map[LDS.128].cadence', 'LSU 128-bit (MIO per SM)', 'lsu'), 'the label too');
  assert.ok(T.pathMatches('x.y', null, '(') === false, 'a regex character is literal');
}

// ---- a row passes the filter
{
  const rows = [
    { path: 'predicate.guard', ops: [], status: 'CONFIRMED' },
    { path: 'forward.same', ops: [], status: 'CONFIRMED' },
    { path: 'predicate.guard_readers.LDGSTS', ops: ['LDGSTS'], status: 'measured' },
    { path: 'pipe_map[LDS.128].cadence', label: 'LSU 128-bit', ops: ['LDS.128', 'LDGSTS'], status: 'CONFIRMED' },
    { path: 'release.read_values.LDGSTS', ops: ['LDGSTS'], status: 'CONFIRMED' },
    { path: 'catalog[FOO].pipe', ops: ['FOO'], status: 'inherited' },
  ];
  const pick = f => rows.filter(r => T.rowMatches(r, f)).map(r => r.path);
  assert.equal(pick({ op: '', statuses: [] }).length, rows.length, 'no filter: every row');
  assert.deepEqual(pick({ op: 'LDGSTS', statuses: [] }),
    ['predicate.guard_readers.LDGSTS', 'pipe_map[LDS.128].cadence', 'release.read_values.LDGSTS'], 'an opcode hides the class rows');
  assert.deepEqual(pick({ op: 'LDGSTS', statuses: [], cls: true }).length, 3, 'the toggle adds nothing until the resolver says what applies');
  assert.deepEqual(pick({ op: 'LDGSTS', statuses: [], cls: true, clsSet: new Set(['predicate.guard']) }).length, 4,
    'then the class values that apply to its class');
  assert.deepEqual(pick({ op: 'LDGSTS', statuses: ['measured'] }), ['predicate.guard_readers.LDGSTS']);
  assert.deepEqual(pick({ op: '', statuses: ['inherited', 'measured'] }), ['predicate.guard_readers.LDGSTS', 'catalog[FOO].pipe']);
  assert.deepEqual(pick({ op: 'guard', statuses: [] }), ['predicate.guard', 'predicate.guard_readers.LDGSTS'],
    'a path word finds a class row without the toggle');
}

// ---- values
{
  assert.equal(T.fmtValue(null), '—');
  assert.equal(T.fmtValue([5, 6]), '5 / 6');
  assert.equal(T.fmtValue(false), 'no');
  assert.equal(T.fmtValue(0.3333333), '0.3333');
  assert.equal(T.fmtValue('issue'), 'issue');
}

// ---- the resolver's status for the filtered opcode (fix: a row never claims its own for a form it weakens)
{
  const row = { path: 'pipe_map[U*].units', ops: ['U*', 'CS2UR'], status: 'CONFIRMED' };
  const eff = { 'pipe_map[U*].units': ['measured'] };
  assert.deepEqual(T.effStatuses(row, { eff }), ['measured'], 'with an opcode answer: the resolver\'s');
  assert.deepEqual(T.effStatuses(row, {}), ['CONFIRMED'], 'without one: the row\'s own');
  assert.ok(!T.rowMatches(row, { op: 'CS2UR', statuses: ['CONFIRMED'], eff }), 'CONFIRMED hides CS2UR\'s U* row');
  assert.ok(T.rowMatches(row, { op: 'CS2UR', statuses: ['measured'], eff }), 'measured shows it');
  assert.ok(T.rowMatches(row, { op: 'LDGSTS', statuses: ['CONFIRMED', 'measured'], eff: { 'x': ['inferred'] } }) === false,
    'a row the query does not name stays out');
  const ld = { path: 'predicate.guard_readers.LDGSTS', ops: ['LDGSTS', 'ISETP'], status: 'measured' };
  const e2 = { 'predicate.guard_readers.LDGSTS': ['measured', 'inferred'] };
  assert.ok(T.rowMatches(ld, { op: 'LDGSTS', statuses: ['inferred'], eff: e2 }), 'any of its statuses for the opcode');
}

// ---- the holds line
{
  const bra = { path: 'predicate.guard_readers.BRA', value: 13, rk: { kind: 'guard', reader: 'BRA' }, holds: [
    { status: 'CONFIRMED', value: 13, pairs: { ISETP: ['BRA'], FSETP: ['BRA'] } },
    { status: 'measured', value: 14, pairs: { 'ISETP.S64': ['BRA'] } },
    { status: 'inferred', value: 13, reason: 'guard_reader_unmeasured', pairs: Object.fromEntries(['PLOP3', 'IADD3', 'LEA', 'LOP3', 'R2P', 'IADD', 'VOTE', 'ELECT'].map(p => [p, ['BRA']])) }] };
  const h = T.holdsText(bra);
  assert.equal(h.text, 'CONFIRMED after ISETP, FSETP · measured (14 cy) after ISETP.S64 · inferred after PLOP3, IADD3, LEA, LOP3, R2P, IADD +2');
  assert.match(h.title, /inferred \(guard_reader_unmeasured\) after PLOP3, IADD3, LEA, LOP3, R2P, IADD, VOTE, ELECT/);
  const ld = { path: 'predicate.guard_readers.LDGSTS', value: 13, rk: { kind: 'guard', reader: 'LDGSTS' }, holds: [
    { status: 'measured', value: 13, pairs: { ISETP: ['LDGSTS.E.LTC128B', 'LDGSTS.E.LTC128B.128'], R2P: ['LDGSTS.E.LTC128B.128'] } }] };
  assert.equal(T.holdsText(ld).text, 'measured after ISETP → .E.LTC128B, .E.LTC128B.128; R2P → .E.LTC128B.128');
  // the weaker groups of a reader with forms: one list when they share their forms, else a count (all in the hover)
  const forms = ['LDGSTS', 'LDGSTS.E.LTC128B', 'LDGSTS.E.LTC128B.64'];
  const ld2 = { ...ld, holds: [ld.holds[0],
    { status: 'inferred', value: 13, pairs: { PLOP3: forms, IADD3: forms } },
    { status: 'inferred', value: 14, pairs: { 'IADD.64': forms, 'ISETP.S64': ['LDGSTS'], FSETP: forms } }] };
  const t2 = T.holdsText(ld2);
  assert.match(t2.text, / · inferred after PLOP3, IADD3 into LDGSTS, \.E\.LTC128B, \.E\.LTC128B\.64 · inferred \(14 cy\) for the other 7 producer–form pairs$/);
  assert.match(t2.title, /ISETP\.S64 → LDGSTS; FSETP → LDGSTS, \.E\.LTC128B, \.E\.LTC128B\.64/);
  const u = { path: 'pipe_map[U*].units', value: 'uniform', rk: { kind: 'rule' }, holds: [
    { status: 'CONFIRMED', forms: ['UIADD3', 'ULOP3'] }, { status: 'measured', forms: ['CS2UR'] }, { status: 'inferred', forms: ['UCLEA'] }] };
  assert.equal(T.holdsText(u).text, 'UIADD3, ULOP3 CONFIRMED · CS2UR measured · UCLEA inferred');
  // a value no form reads is named with each form's own
  const m = { path: 'pipe_map[MATCH].busy', value: 2, unit: 'cy/op/SM', rk: { kind: 'rule' },
    holds: [{ status: 'CONFIRMED', value: 4, unit: 'cy/op (one warp)', forms: ['MATCH', 'REDUX'] }] };
  assert.equal(T.holdsText(m).text, 'MATCH, REDUX CONFIRMED (4 cy/op (one warp))');
  assert.equal(T.holdsText({ path: 'x' }), null, 'nothing to say: no line');
  const mv = { path: 'forward.class_b_pairs.MOV|LDG', rk: { kind: 'pair' }, holds: [{ status: 'measured', forms: ['A0h0 (lsu_pairs:MOV|LDG|address)'] }] };
  assert.equal(T.holdsText(mv).text, 'measured at A0h0 (lsu_pairs:MOV|LDG|address)');
  // an opcode's own answer replaces the row's holds
  assert.equal(T.holdsText(u, [{ status: 'measured', forms: ['CS2UR'] }]).text, 'CS2UR measured');
}

// ---- a root filter admits a more specific form: marked as that form's, never as the root's
{
  assert.deepEqual(T.otherForms(['IMNMX.U32'], 'IMNMX'), ['IMNMX.U32']);
  assert.deepEqual(T.otherForms(['IMNMX', 'IMNMX.U32'], 'IMNMX'), [], 'the root itself: its own row');
  assert.deepEqual(T.otherForms(['LDGSTS'], 'LDGSTS.E.LTC128B'), ['LDGSTS'],
    'a key the query refines is the key\'s, unless the resolver reads it for the query');
  assert.deepEqual(T.otherForms(['F2F', 'I2F'], 'F2F.F64'), ['F2F'], 'sm_100a F2F.F64 against pipe_map[MUFU]');
  assert.deepEqual(T.otherForms(['ATOMS'], 'ATOMS.ADD'), ['ATOMS']);
  assert.deepEqual(T.otherForms(['U*'], 'UIADD3'), ['U*']);
  assert.deepEqual(T.otherForms(['U*', 'UIADD3'], 'UIADD3'), [], 'named exactly: its own row');
  assert.deepEqual(T.otherForms(['F2F', 'F2F.F64.F32'], 'F2F.F64'), ['F2F'], 'a broader tag says more than a narrower one');
  assert.deepEqual(T.otherForms(['IADD.64'], 'IADD'), ['IADD.64']);
  assert.equal(T.STATUS_WORD.unconfirmed, 'not confirmed', 'the op route failed: a status of its own');
}

// ---- the resolver's unit values for the opcode, and the class toggle's class-wide values
{
  const xu = { path: 'units.xu.release', ops: [], status: 'CONFIRMED' };
  const same = { path: 'forward.same', ops: [], status: 'CONFIRMED' };
  const shm = { path: 'units.lsu.shared_memory.banks', ops: [], status: 'CONFIRMED' };
  const names = new Set(['units.xu.release']), clsSet = new Set(['issue.per_cycle']);
  assert.ok(T.rowMatches(xu, { op: 'MUFU', names, clsSet }), 'a unit value the resolver gives MUFU shows');
  assert.ok(!T.rowMatches(same, { op: 'MUFU', cls: true, names, clsSet }), 'class-wide is the class\'s, not every opless row');
  assert.ok(!T.rowMatches(shm, { op: 'MUFU', cls: true, names, clsSet }));
  assert.ok(T.rowMatches({ path: 'issue.per_cycle', ops: [] }, { op: 'MUFU', cls: true, names, clsSet }));
  assert.ok(!T.rowMatches({ path: 'issue.per_cycle', ops: [] }, { op: 'MUFU', cls: false, names, clsSet }), 'only with the toggle');
}

// ---- a pair's holds carry each position's cycles
{
  const fsel = { path: 'forward.class_b_pairs.FSEL|DFMA', value: 3, rk: { kind: 'pair' }, holds: [
    { status: 'CONFIRMED', value: 3, forms: ['D0h0'] }, { status: 'measured', value: 1, forms: ['D1h0', 'D2h0'] }] };
  assert.equal(T.holdsText(fsel).text, 'CONFIRMED 3 cy at D0h0 · measured 1 cy at D1h0, D2h0');
}

// ---- the evidence cells: the GPU, date and method, counted noise rounds, and no record path
{
  const row = { path: 'release.values.LDG', section: 'release', value: 36, unit: 'cy', status: 'CONFIRMED', ops: ['LDG'],
    scope: 'release', noise: 2, load: 'release', source: { gpu: 'NVIDIA B200 (GB100)', date: '2026-09-29', method: 'clock cell' } };
  const data = { scopes: { release: { load: { status: 'CONFIRMED' }, load_note: 'holds at every occupancy' } } };
  const html = T.rowHtml(row, 0, data);
  assert.match(html, /NVIDIA B200 · 2026-09-29/);
  assert.match(html, /clock cell/);
  assert.match(html, /noise ×2/);
  assert.match(html, />load</);
  assert.ok(!/tl-rec|record/.test(html), 'no record path or copy button');
  const det = T.detailHtml(row, data);
  assert.match(det, /holds at every occupancy/);
  assert.match(det, /2 noise-shape rounds hold it/);
  // a value without its own source shows its scope's
  const ev = T.evidenceOf({ scope: 's' }, { s: { source: { gpu: 'L4' }, rounds: 3 } });
  assert.equal(ev.src.gpu, 'L4'); assert.equal(ev.rounds, 3);
  assert.equal(T.quantityName('issue.per_cycle'), 'Issue rate');
}
