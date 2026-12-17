
// doc.timing comes from the per-arch timing law (sass-isa/timing/law.json via resolve.py), each number
// {value, unit, status, source}. pipes.json's latency_cy is never shown as a latency: it is
// ptxas's minimum spacing.
const MEASURED = new Set(['CONFIRMED', 'measured']);
const TIMING_WORD = { inherited: 'inherited from another arch', assumed: 'assumed', inferred: 'inferred', nvidia: "NVIDIA's figure",
  undecided: "unconfirmed" };
// Where a pipe label comes from, in words, from pipes.json's pipe_provenance as isa_atlas_doc serves it:
// its basis, the arch whose evidence gives the label (from_arch), and whether a copied label was confirmed.
const PIPE_BASIS = {
  measured: a => `measured on ${a}`,
  'no-issue': a => `NCU on ${a} counts no issue on any pipe, so the label is kept for scheduling, not a measured port`,
  identical: a => `copied from ${a}, where the instruction is unchanged`,
  inherited: a => `assumed from ${a}, not measured on this arch`,
  undecided: a => (a ? `assumed from ${a}, ` : '') + 'unconfirmed on this arch',
  unverified: () => 'measured on no arch',
  unknown: () => 'no evidence names a pipe',
};
function pipeFrom(pp) {
  const say = pp && PIPE_BASIS[pp.basis];
  return say ? `\npipe from: ${say(pp.from_arch || '')}${pp.confirmed ? ' (the copy is confirmed)' : ''}` : '';
}
// An unchanged instruction's value taken from its donor arch (timing/identical.json).
const identicalTo = f => (!!f && f.status === 'inherited' && /^identical to /.test(f.rule || '') ? f.rule : '');
// A number shows only where silicon measured it on this arch, or for an instruction unchanged against its
// donor where the donor measured it (`donor_status`). Inferred, inherited, assumed or NVIDIA figures are no
// number on the page, in a chip or a hover.
const hasValue = f => !!f && f.value != null;
const measuredNum = f => hasValue(f) && (MEASURED.has(f.status) || (!!identicalTo(f) && MEASURED.has(f.donor_status)));
function timingTag(f) {
  if (!f || MEASURED.has(f.status)) return '';
  if (identicalTo(f)) return identicalTo(f);
  return TIMING_WORD[f.status] || f.status || "unknown";
}
// `num`: f is a number (no value unless measured); else a label with its status. Where it was measured
// comes from timing/law_evidence.json (the GPU, date and method), which the server folds into `source`.
function timingTip(label, f, arch, num) {
  if (!(num ? measuredNum(f) : hasValue(f))) return `${label}: not measured on ${arch}`;
  const s = f.source || {};
  const at = `${s.gpu ? ' on ' + s.gpu : ''}${s.date ? ', ' + s.date : ''}`;
  const out = [`${label}: ${f.value}${f.unit && f.unit !== 'unit' ? ' ' + f.unit : ''}`,
    MEASURED.has(f.status) ? `measured${at}`
      : num && identicalTo(f) ? `not measured on ${arch}: ${identicalTo(f)}, measured there${at}`
        : `not measured on ${arch}: ${timingTag(f)}`];
  if (s.method) out.push('how: ' + s.method);
  return out.join('\n');
}
// The law's `fma` unit is the FMA lite sub-pipe (NCU's pipe_fma is the whole FMA pipe).
const LAW_UNIT_WORD = { fma: 'fmalite', fmaheavy: 'fmaheavy' };
function lawHolds(t) {
  const u = t.units, m = t.mode;
  if (!u || !Array.isArray(u.value) || !u.value.length) return '';
  const names = u.value.map(x => LAW_UNIT_WORD[x] || x);
  const how = names.length < 2 ? names[0]
    : m && m.value === 'both' ? `${names.join(' and ')} at once` : `${names.join(' or ')}, one per instruction`;
  return `\nthe timing law (the SM pipeline model) holds ${how}` + (timingTag(u) ? ` (${timingTag(u)})` : '');
}
// As KernelScope's pipe column writes them (webui/panes_sass.js PIPE_SHOWN): display only, pipe_label stays the key.
const PIPE_SHOWN = { 'fma(heavy|lite)': 'fma', 'fma(heavy)': 'fma-heavy', 'fma(lite)': 'fma-lite', 'fma(heavy+lite)': 'fma-dual' };
const pipeShown = v => (Object.prototype.hasOwnProperty.call(PIPE_SHOWN, v) ? PIPE_SHOWN[v] : v);
function pipeLabelTip(t, pl) {
  const tag = timingTag(pl);
  const sub = pl.subpipe_detail ? `\nsub-pipes: ${pl.subpipe_detail}` + (pl.subpipe_source ? ` [${pl.subpipe_source}]` : '') : '';
  return (t.form ? `timing of ${t.form}\n` : '') + `pipe: ${pl.value}` + (tag ? ` (${tag})` : '') + sub
    + pipeFrom(pl.pipe_provenance) + lawHolds(t);
}
// [{text, tip, est}] for the pipe chip and the latency chip; est marks a value not measured on this arch.
function timingParts(t, arch) {
  const unitOf = f => (f.unit && f.unit !== 'unit' ? ' ' + f.unit : '');
  const pipe = [], lat = [];
  // The pipe's name is the catalog's pipe_label; t.pipe is only the law's first unit (fmaheavy for HFMA2
  // and FFMA alike). Where the law routes the form elsewhere (law_agrees false), pipe_label.shown picks the
  // name and the hover says what the other source names.
  const pf = t.pipe, pl = t.pipe_label;
  const useLabel = !!(pl && pl.value != null && !pl.law_overrides);
  const shown = useLabel ? pl : hasValue(pf) ? pf : null;
  const lawElse = useLabel && pl.law_agrees === false && hasValue(pf);
  if (useLabel) pipe.push({ text: pipeShown(String(pl.value)), bold: true, est: !!timingTag(pl),
    tip: pipeLabelTip(t, pl) + (lawElse ? `\n\nthe timing law routes it to ${String(pf.value).replace(/^pipe_/, '')}`
      + `${timingTag(pf) ? ` (${timingTag(pf)})` : ''}: the timing law and the pipe catalog disagree on this pipe` : '') });
  else if (shown) pipe.push({ text: String(pf.value).replace(/^pipe_/, ''), bold: true,
    tip: (t.form ? `timing of ${t.form}\n` : '') + timingTip('pipe', pf, arch) + pipeFrom(pf.pipe_provenance)
      + (pl && pl.value != null ? `\n\nthe pipe catalog names it ${pl.value}${timingTag(pl) ? ` (${timingTag(pl)})` : ''}: `
        + 'the timing law and the pipe catalog disagree on this pipe' + pipeFrom(pl.pipe_provenance) : ''),
    est: !!timingTag(pf) });
  // The SM's peak where measured, else the SMSP cadence where that was. A peak derived from a cadence is
  // not a measurement.
  const pk = t.peak, cd = t.cadence;
  const rate = measuredNum(pk) ? pk : measuredNum(cd) ? cd : null;
  if (rate) {
    const tips = [[rate === pk ? 'peak issue rate' : 'issue cadence', rate], [rate === pk ? 'issue cadence' : 'peak issue rate', rate === pk ? cd : pk]]
      .filter(([, f]) => measuredNum(f)).map(([l, f]) => timingTip(l, f, arch, true));
    pipe.push({ text: `${rate.value}${unitOf(rate)}`, tip: tips.join('\n\n'), est: !!identicalTo(rate) });
  }
  // The operand rule's other rate belongs to its own section's evidence (sm_103a F2F.F64's 19 cy is drawn
  // from I2F.F64.RP though it reads "measured"), so its number is never shown.
  const orule = t.operand_rule;
  if (orule && rate) pipe[pipe.length - 1].tip += `\n\nWith ${orule.when}: another rate (not measured for this form)`;
  else if (orule && pipe.length) pipe[0].tip += `\n\n${orule.when}`;
  const tags = [...new Set([shown].filter(hasValue).map(timingTag).filter(Boolean))];
  if (lawElse) tags.push(`timing law: ${String(pf.value).replace(/^pipe_/, '')}`);
  else if (shown && shown === pf && pl && pl.value != null) tags.push(`pipe catalog: ${pl.value}`);
  // A rate's tags ride after the rate: a CONFIRMED rate next to "inherited from another arch" read as inherited.
  const rateTags = orule ? [orule.cadence || orule.peak ? 'slower with ' + orule.when : 'varies with the operands'] : [];
  if (rate && identicalTo(rate) && !tags.includes(identicalTo(rate))) rateTags.unshift(identicalTo(rate));
  const lt = (label, f) => timingTip(label, f, arch, true);
  const rs = t.raw_same, rx = t.raw_cross, far = t.raw_far;
  const extra = [];
  if (measuredNum(far)) extra.push(lt(`read-after-write latency to ${t.far && t.far.when === 'xu' ? 'an XU consumer' : 'a consumer on no fixed pipe'}`, far));
  if (measuredNum(rs)) {
    const cross = measuredNum(rx);
    const bar = measuredNum(t.bar_release) ? lt('it also sets a scoreboard, freed at', t.bar_release) : null;
    const tip = [lt('read-after-write latency, consumer in the same forwarding domain', rs),
      cross ? null : 'across domains: not measured', ...extra, bar].filter(Boolean).join('\n\n');
    lat.push({ text: `${rs.value}${unitOf(rs)}`, tip });
    if (cross && rx.value !== rs.value)
      lat.push({ text: `${rx.value}${unitOf(rx)} across domains`, tip: lt('read-after-write latency, consumer in another forwarding domain', rx) });
    // A head that writes a predicate too (IADD3's carry-out).
    const up = t.upred_result;
    if (up && measuredNum(up.data)) lat.push(upredPart(up, lt));
    const pr = t.pred_result;
    if (pr && measuredNum(pr.pred_data)) {
      lat.push({ text: `predicate ${pr.pred_data.value}${unitOf(pr.pred_data)}`,
        tip: lt('its predicate result read as data', pr.pred_data)
          + (measuredNum(pr.pred_guard) ? '\n\n' + lt('... read as a guard (@P)', pr.pred_guard) : '') });
    }
  } else if (t.upred_result && measuredNum(t.upred_result.data)) {
    const up = t.upred_result;
    lat.push(upredPart(up, lt));
    if (measuredNum(up.guard)) lat.push({ text: `${up.guard.value}${unitOf(up.guard)} as a guard`, tip: lt('the uniform predicate read as a guard (@UP)', up.guard) });
  } else if (measuredNum(t.pred_data) || measuredNum(t.pred_guard)) {
    // As data and as a guard; either can be the one measured (sm_100a: the guard).
    const pd = t.pred_data, pg = t.pred_guard;
    if (measuredNum(pd)) lat.push({ text: `predicate ${pd.value}${unitOf(pd)}`, tip: lt('the predicate read as data', pd) });
    if (measuredNum(pg)) lat.push({ text: measuredNum(pd) ? `${pg.value}${unitOf(pg)} as a guard` : `predicate as a guard ${pg.value}${unitOf(pg)}`,
      tip: lt('the predicate read as a guard (@P)', pg) + (measuredNum(pd) ? '' : '\n\n' + lt('the predicate read as data', pd)) });
  } else if (measuredNum(t.raw_d1) || measuredNum(t.raw_d0)) {
    // An MMA's result lands in two halves: the whole D, and when its first rows are there.
    const d0 = t.raw_d0, d1 = t.raw_d1;
    const whole = measuredNum(d1);
    const first = measuredNum(d0) && (!whole || d0.value !== d1.value);
    if (whole) lat.push({ text: `${d1.value}${unitOf(d1)}`, tip: lt('the whole result (D)', d1) + mmaInTip(t.mma_in) });
    if (first && !whole) lat.push({ text: `first rows ${d0.value}${unitOf(d0)}`, tip: lt('the first row half of the result (D0, D1)', d0)
      + '\n\n' + lt('the whole result (D)', d1) + mmaInTip(t.mma_in) });
    else if (first) lat.push({ text: `first rows ${d0.value}${unitOf(d0)}`, tip: lt('the first row half of the result (D0, D1)', d0) });
  } else if (t.control && (t.control.rows || []).some(r => r.field && MEASURED.has(r.field.status))) {
    // Cycles from this row's issue until the next row issues (one warp); measured rows only.
    for (const r of t.control.rows) {
      const f = r.field;
      if (!f || !MEASURED.has(f.status) || f.value == null) continue;
      const num = typeof f.value === 'number';
      lat.push({ text: !num ? `${r.label}: its own stall` : r.added ? `${r.label}: +${f.value} cy` : `${r.label} ${f.value} cy`,
        tip: timingTip(r.label, f, arch) });
    }
  } else if (loadLevels(t).length) {
    // By the level that serves it (L1 36 · L2 348 · DRAM 929 on GB202): one number would hide a 25x spread.
    const rr = t.read_release, lv = loadLevels(t);
    lv.forEach(([L, f], i) => lat.push({ text: `${L} ${f.value}${unitOf(f)}`,
      tip: [lt(`the result from ${L}: issue to the scoreboard's release, one warp`, f),
        L === 'L2' && ((t.levels || {}).L1 || {}).reason === 'l1_bypass' ? 'this form never hits L1' : null,
        i === 0 && measuredNum(rr) ? lt('issue to the sources read (they can be overwritten after it)', rr) : null].filter(Boolean).join('\n\n') }));
  } else if (releaseShown(t.release) || measuredNum(t.read_release)) {
    // A store has no result: its sources' release.
    const rl = t.release, rr = t.read_release;
    const readTip = measuredNum(rr) ? lt('issue to the sources read (they can be overwritten after it)', rr) : null;
    if (releaseShown(rl)) {
      const tip = [lt(`issue to scoreboard release${rl.level ? `, the data from ${rl.level}` : ''}: a consumer that waits on the scoreboard reads the result then`, rl), readTip, ...extra].filter(Boolean).join('\n\n');
      lat.push({ text: `${rl.level ? rl.level + ' ' : ''}${rl.value}${unitOf(rl)}`, tip });
    } else if (measuredNum(rr)) {
      lat.push({ text: `sources read by ${rr.value}${unitOf(rr)}`, tip: [readTip, ...extra].filter(Boolean).join('\n\n') });
    }
  }
  // Nothing measured means no latency at all. A guard reader's predicate is read at the guard distance.
  if (measuredNum(t.pred_read)) lat.push(guardReadPart(t.pred_read, lt, t.up_read));
  // Latencies the donor measured are said once, after them.
  const found = new Set();
  const scan = x => {
    if (!x || typeof x !== 'object') return;
    if (Array.isArray(x)) { x.forEach(scan); return; }
    if (identicalTo(x) && measuredNum(x)) found.add(identicalTo(x));
    for (const [k, v] of Object.entries(x)) if (k !== 'source') scan(v);
  };
  for (const [k, v] of Object.entries(t)) if (!RATE_KEYS.has(k)) scan(v);
  return { pipe, lat, tags, rateTags, latTags: [...found] };
}
const RATE_KEYS = new Set(['pipe', 'pipe_label', 'units', 'mode', 'cadence', 'peak', 'operand_rule', 'form', 'law', 'calibration', 'fixed', 'far', 'identical']);
// Where data come through the memory hierarchy (`level`), only at the level its record names (not LDC).
const releaseShown = f => measuredNum(f) && (!('level' in f) || !!f.level);
// [[level, field]] in L1, L2, DRAM order; a level asked of a form another level serves is said once.
function loadLevels(t) {
  const lv = t && t.levels;
  if (!lv) return [];
  return ['L1', 'L2', 'DRAM'].filter(L => measuredNum(lv[L]) && (!lv[L].level || lv[L].level === L)).map(L => [L, lv[L]]);
}
// The guard distance, the 64-bit producer's where measured, and the producers it was measured after.
function guardReadPart(gr, lt, ur) {
  const rows = gr.by_producer || [];
  const names = f => rows.filter(f).map(r => r.producer).join(', ');
  const meas = names(r => MEASURED.has(r.status) && !r.wide), meas64 = names(r => MEASURED.has(r.status) && r.wide);
  const unmeasured = names(r => !MEASURED.has(r.status));
  const w64 = gr.value64 != null && gr.value64 !== gr.value && MEASURED.has(gr.status64);
  const withs = [meas ? `measured on silicon after ${meas}` : '', meas64 && w64 ? `${gr.value64} cy measured after ${meas64}` : ''].filter(Boolean).join('; ');
  const tip = [lt('its predicate operand, read as a guard, counted from its producer\'s issue', gr),
    `its producer must issue at least ${gr.value} cy earlier${w64 ? ` (${gr.value64} after a 64-bit producer)` : ''}; closer, the read sees the old predicate`,
    withs || unmeasured ? [withs, unmeasured ? `not measured after ${unmeasured}` : ''].filter(Boolean).join('\n') : null];
  // BRA.U with a UP0 operand: the upredicate law's read.
  if (measuredNum(ur)) {
    const prods = (ur.producers || []).filter(p => p !== 'VOTEU');
    tip.push(lt('where it also has a uniform predicate operand (BRA.U UP0), that read', ur)
      + `\nafter ${prods.join(' / ') || 'the measured producers'}${ur.voteu != null ? `; ${ur.voteu} cy after VOTEU` : ''}; after another producer: not measured`);
  }
  return { text: `predicate operand ${gr.value} cy after its producer (guard)`, tip: tip.filter(Boolean).join('\n\n') };
}
// Read as data, with the other readers in the hover where measured.
function upredPart(up, lt) {
  const parts = [lt('the uniform predicate read as data (USEL, UIADD3.X, PLOP3)', up.data),
    measuredNum(up.chain) ? lt('... by another UISETP / UPLOP3', up.chain) : null,
    measuredNum(up.bra) ? lt('... as BRA.U\'s operand', up.bra) : null,
    measuredNum(up.guard) ? lt('... as a guard (@UP)', up.guard) : null].filter(Boolean);
  return { text: `uniform predicate ${up.data.value} cy`, tip: parts.join('\n\n') };
}
// Measured positions in order, a run of equal value said once (A0–A1: 6 cy); the others named without a number.
function mmaInTip(mi) {
  if (!mi || !mi.positions) return '';
  const ks = Object.keys(mi.positions), runs = [], not = [];
  for (const k of ks) {
    const f = mi.positions[k], last = runs[runs.length - 1];
    if (!measuredNum(f)) { not.push(k); continue; }
    const grp = k.replace(/\d+$/, '');
    if (last && last.grp === grp && last.v === f.value && last.next === k) { last.to = k; last.next = nextPos(k); }
    else runs.push({ from: k, to: k, grp, v: f.value, next: nextPos(k) });
  }
  if (!runs.length) return '';
  return '\n\nits sources, ready after a producer (cy):\n' + runs.map(r => `  ${r.from}${r.to !== r.from ? '–' + r.to : ''}: ${r.v} cy`).join('\n')
    + (not.length ? `\n  not measured: ${not.join(', ')}` : '');
}
const nextPos = k => k.replace(/\d+$/, n => String(+n + 1));
// A declared head nothing printed has no timing of its own: the chip says whose numbers it shows.
function declaredNote(parts, t, c) {
  if (!parts || !t || !t.form || !c || !c.decl || !c.head || c.head === t.form) return parts;
  parts.rateTags = [...(parts.rateTags || []), `for ${t.form}`];
  if (parts.pipe[0]) parts.pipe[0].tip = `${c.head} is declared, not seen: these are ${t.form}'s numbers, and the law may time this head differently\n\n` + parts.pipe[0].tip;
  return parts;
}
// Without the law: the catalog's pipe, and its peak only under resolve._catalog_prov's gate (measured on
// this arch, peak_evidence measured or confirmed, not the seed hypothesis). Never a latency.
const catalogPeakMeasured = p => /^measured/.test(p.status || '') && ['measured', 'confirmed'].includes(p.peak_evidence)
 ;
function pipeParts(p, arch) {
  if (!p || !p.pipe) return null;
  const est = !/^measured/.test(p.status || '');
  const pipe = [{ text: p.pipe_label ? pipeShown(p.pipe_label) : p.pipe.replace(/^pipe_/, ''), bold: true, tip: `pipeline · ${p.status || 'unknown'}`
    + `${p.subpipe_detail ? '\nsub-pipes: ' + p.subpipe_detail : ''}${pipeFrom(p.pipe_provenance)}`,
    est: p.pipe_provenance ? !!p.pipe_provenance.assumed : est }];
  if (p.peak_inst_per_sm_cy != null && catalogPeakMeasured(p))
    pipe.push({ text: `${p.peak_inst_per_sm_cy} inst/SM/cy`, tip: `peak issue rate · warp instructions per SM per cycle` });
  return { pipe, lat: [], tags: est && p.status ? [String(p.status)] : [] };
}

export { declaredNote, mmaInTip, pipeParts, pipeShown, timingParts, timingTip };
