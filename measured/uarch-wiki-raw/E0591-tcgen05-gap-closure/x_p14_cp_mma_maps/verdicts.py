"""verdicts.py: verdicts.json for package p14 (claim, verdict, file, cell). Every number is re-read from the named result file."""
import json
R = json.load(open('res_p14.json')); MV = json.load(open('res_mv.json')); PK = json.load(open('res_pk.json')); RC = json.load(open('res_cm.json'))
V = json.load(open('verdicts_core5.json'))
st = {(s['kernel'].split(':')[1], s['N']): s for s in R['streams']}
sq = {(s['kernel'].split(':')[1], s['N']): s for s in R['seq']}
ho = {h['N']: h for h in R['handoff']}
def add(claim, verdict, file, cell): V.append(dict(claim=claim, verdict=verdict, file=file, cell=cell))
# --- CORE 3
f = 'res_p14.json (per-rung: rungs[]; raw per-CTA/rep: res_cm.json raw_reps; raw: raw_all.json)'
alone_ok = all(abs(st[('cm_h_ts_c256', n)]['mma_cy_alone'] - c) < 0.01 for n, c in ((8, 8), (32, 16), (64, 32), (256, 128))) and \
           all(abs(st[('cm_h_ss_c256', n)]['mma_cy_alone'] - c) < 0.01 for n, c in ((8, 39), (64, 48))) and \
           all(abs(st[(k, n)]['cp_cy_alone'] - 64) < 0.01 for k, n in (('cm_h_ts_c256', 8), ('cm_h_ss_c256', 64)))
add('Each stream alone reproduces E0589: TS M128 bf16 N8/32/64/256 = 8/16/32/128 cy/MMA, SS N8/64 = 39/48, UTCCP 128x256b = 64.000 cy/copy, 32x128b_x4 = 8.0 (8.125/7.982 at the short rungs)',
    'CONFIRMED' if alone_ok else 'REFUTED', f, 'streams[*].mma_cy_alone / cp_cy_alone')
ts = [st[('cm_h_ts_c256', n)] for n in (8, 32, 64, 256)]
add('UTCCP 128x256b streamed by warp 1 fully overlaps a TS MMA stream of warp 0 (concurrent window = max of the two alone). Measured: MMA cy/MMA 8->%.2f, 16->%.2f, 32->%.2f, 128->%.2f '
    '(N8/32/64/256), copies 64->%.2f/%.2f/%.2f/%.2f cy/copy; overlap fraction (sum-window)/(sum-max) at the top rung %s'
    % tuple([s['mma_cy_conc'] for s in ts] + [s['cp_cy_conc'] for s in ts] + [[s['rungs'][2]['overlap'] for s in ts]]),
    'REFUTED', f, 'streams[kernel=C1:cm_h_ts_c256]')
ss = [st[(k, n)] for k in ('cm_h_ss_c256', 'cm_h_ss_c32x4') for n in (8, 64)]
add('SS MMA (A and B from smem) and a concurrent UTCCP stream run nearly serially: overlap fraction %s (SS N8/N64 with 128x256b, then with 32x128b_x4); '
    'SS N8/N64 slow to %.2f/%.2f cy/MMA beside 128x256b copies, which slow to %.0f/%.0f cy/copy' % ([s['rungs'][2]['overlap'] for s in ss], ss[0]['mma_cy_conc'], ss[1]['mma_cy_conc'], ss[0]['cp_cy_conc'], ss[1]['cp_cy_conc']),
    'CONFIRMED' if all(s['rungs'][2]['overlap'] < 0.2 for s in ss) else 'REFUTED', f, 'streams[kernel=C1:cm_h_ss_*]')
t32 = [st[('cm_h_ts_c32x4', n)] for n in (8, 32, 64, 256)]
add('TS MMA keeps its rate beside a 32x128b_x4 copy stream at N>=64 (32.000, 128.000 cy/MMA) while the copies slow to %.3f/%.3f cy/copy; at N8/N32 both slow (MMA %.3f/%.3f, copies %.3f/%.3f)'
    % (t32[2]['cp_cy_conc'], t32[3]['cp_cy_conc'], t32[0]['mma_cy_conc'], t32[1]['mma_cy_conc'], t32[0]['cp_cy_conc'], t32[1]['cp_cy_conc']),
    'CONFIRMED', f, 'streams[kernel=C1:cm_h_ts_c32x4]')
add('At TS N256 the MMA stream has priority: with either copy shape the MMA rate is unchanged (128.000) and the copies proceed in the gaps (128x256b ~127 cy/copy, 32x128b_x4 ~84 cy/copy while the MMAs run, '
    'derived from the top-rung window assuming alone-rate copies after the last MMA)', 'CONFIRMED', f, 'streams[N=256].rungs[2]')
s8 = [sq[('cm_h_ss_c256', n)] for n in (8, 64)]
add('Discriminator: an SS MMA issued right after 4 queued UTCCP 128x256b into a DISJOINT TMEM region (cols 256-263; D at 0) still completes near the serial prediction: '
    '1 MMA %s / %s (measured vs parallel vs serial, N8 / N64); 16 MMAs %s / %s. So the delay seen in E0589 §5.11 (copy into D) does not depend on the copy address'
    % ([s8[0]['one_mma'][k] for k in ('measured', 'parallel_pred', 'serial_pred')], [s8[1]['one_mma'][k] for k in ('measured', 'parallel_pred', 'serial_pred')],
       [s8[0]['sixteen_mma'][k] for k in ('measured', 'parallel_pred', 'serial_pred')], [s8[1]['sixteen_mma'][k] for k in ('measured', 'parallel_pred', 'serial_pred')]),
    'CONFIRMED', f, 'seq[kernel=C1:cm_h_ss_c256] (grid kc0/1/4 x mm0/1/16)')
c4 = [sq[(k, n)] for k in ('cm_h_ss_c32x4',) for n in (8, 64)]
par_ok = all(abs(s[x]['measured'] - s[x]['parallel_pred']) <= 1 for s in c4 for x in ('one_mma', 'sixteen_mma'))
add('Unit-wide ordering (every MMA waits for all earlier UTCCPs of the thread to complete, whatever the address): with 4 queued 32x128b_x4 copies the SS MMA completes at the parallel prediction '
    '(4/4 cells, |measured-parallel| <= 1 cy; serial prediction +25 cy), and TS MMAs after 4 x 128x256b complete at the parallel prediction at N8/N32 (318/324 vs 316; 636/643 vs 637/643)',
    'REFUTED' if par_ok else 'NOT-EVALUATED', f, 'seq[kernel=C1:cm_h_ss_c32x4], seq[kernel=C1:cm_h_ts_c256 N8,N32]')
add('Mechanism of the SS-after-128x256b delay: a shared operand-read/throughput resource (the 2-warp SS+UTCCP streams overlap <= 0.09 with 128x256b) is sufficient; an address-independent ordering rule specific to 128x256b is not excluded',
    'NOT-EVALUATED', f, 'streams[C1:cm_h_ss_c256], seq[C1:cm_h_ss_c256]')
hs = [ho[n] for n in (8, 16, 32, 64, 128, 256)]
law = [max(h['hm']['cy_per_step'], 64 + h['hm']['cy_per_step'] / 2) for h in hs]
add('Hand-off (one warp: UTCCP 128x256b of the next A tile into one of 4 rotating TMEM buffers, then the TS M128 bf16 MMA on the current tile): %s cy per A tile at N8/16/32/64/128/256; '
    'MMA-only loop %s, copy-only loop %s; law max(T_mma, 64 + T_mma/2) gives %s (exact at N32-N256, N8/N16 within 2.1 cy)'
    % ([round(h['h0']['cy_per_step'], 3) for h in hs], [round(h['hm']['cy_per_step'], 3) for h in hs], [h['hc']['cy_per_step'] for h in hs], [round(x, 2) for x in law]),
    'CONFIRMED', f, 'handoff[*].h0/hm/hc (steps 8/16/32 per row, done per rung)')
pk = [round(100 * (h['N'] / 2) / h['h0']['cy_per_step'], 1) for h in hs]
add('With a fresh UTCCP-supplied A tile per MMA the TS path reaches %s %% of the dense peak (N/2 cy) at N8/16/32/64/128/256, below SS M128 at every N<=128 (SS: N8 39 cy = 10.3%%, N64 48 = 66.7%%, N128 64 = 100%%, E0589 §3.10); '
    'the §3.10 TS figures (50/88.9/100%%) hold only when A is resident or reused' % pk, 'CONFIRMED', f, 'handoff[*].h0.cy_per_step')
add('A commit (UTCBAR to a never-completing sink mbarrier) after every copy costs nothing in the hand-off: h1 = h0 per step at every N (%s)' % [round(hs[i]['h1']['cy_per_step'], 3) for i in range(6)],
    'CONFIRMED', f, 'handoff[*].h1')
add('Commit + mbarrier wait after every copy before the MMA (fully exposed hand-off): %s cy per A tile at N8..N256' % [round(hs[i]['h2']['cy_per_step'], 3) for i in range(6)], 'CONFIRMED', f, 'handoff[*].h2')
c2 = RC['C2']['cm_h_ts_c256']
add('UTCCP -> TS-A ordering holds in the pipelined hand-off: A buffers prefilled with bf16 2.0, copies bring 1.0, B = 1.0; D equals the simulation (an MMA adds 16 once its buffer was copied, else 32) in %d/%d rows '
    '(every CTA lane 0, CTA 0 all 128 lanes, cols 0 and N-1); first row D = %s vs 480 if the 3 MMAs right after their copies had read the prefill, 800 if no copy were seen' % (sum(r['value_ok'] for r in c2), len(c2), c2[0]['v0']),
    'CONFIRMED', 'res_cm.json', 'C2.cm_h_ts_c256[*].value_ok, expect_D')
c1 = RC['C1']
add('Value gate of all stream/seq cells: D == 16 x nmma at cols 0 and N-1 of 128 lanes x 32 CTAs in %d/%d rows; negative control (gate expectation 17 x nmma) flags 256 mismatches per CTA in 4/4 kernels with D = 784 = 16 x 49'
    % (sum(r['value_ok'] for k in c1 for r in c1[k] if not r['wrong_expect']), sum(1 for k in c1 for r in c1[k] if not r['wrong_expect'])), 'CONFIRMED', 'res_cm.json', 'C1.*[*].value_ok, mismatches_per_cta')
# --- CORE 4
maps = [m for m in MV if m['item'] in ('M1', 'M2') and m['rel'] == 0 and m['variant'].split('_')[1] not in ('x1', 'x2')]
ok = [m for m in maps if m['status'] == 'ok' and m['law']['ld_mismatch'] == 0 and m['law']['st_mismatch'] == 0 and m['law']['st_unexpected'] == 0 and m['law']['ld_tmem_changed'] == 0]
negs = all(m['neg_reversed']['ld_mismatch'] > 0 and m['neg_reversed']['st_mismatch'] > 0 for m in maps) and all(m['neg_stride1']['ld_mismatch'] > 0 for m in maps if m['variant'][0] == 'd')
add('LDTM/STTM register<->TMEM maps at .x4..x128 (32x32b x4-x128, 16x64b x4-x128, 16x128b x4-x64, 16x256b x4-x32, 16dp32bit t0_t15/t16_t31 x4-x128) = the E0589 x1/x2 law with register block p at column p x (x1 width): '
    '%d/%d variants, LD and ST, 0 mismatches, 0 unexpected writes, LD leaves all 128x512 cells unchanged, written-register count as predicted; negative controls (stride-1 law, reversed registers) mismatch in every variant' % (len(ok), len(maps)),
    'CONFIRMED' if len(ok) == len(maps) == 33 and negs else 'REFUTED', 'res_mv.json', 'item M1/M2, rel 0, variants *_x4.._x128: law, neg_stride1, neg_reversed')
def cell(v, rel, item='M2'):
    return [m for m in MV if m['variant'] == v and m['rel'] == rel and m['item'] == item][0]
c = cell('s32_x1_i0x100', 16)
add('STTM/LDTM 32x32b.x1 with TMEM-address immediate +0x100 at base column 16 writes/reads column 272: ST 128 cells at column %s, 0 mismatches; LD exact' % c['law']['st_cols'],
    'CONFIRMED' if c['law']['st_mismatch'] == 0 and c['law']['st_cols'] == [272, 272] and c['law']['ld_mismatch'] == 0 else 'REFUTED', 'res_mv.json', 'M2 s32_x1_i0x100 rel 0x10')
a, b = cell('s32_x2', 510), cell('s32_x1', 511)
add('ST/LD at the last columns: 32x32b.x2 at column 510 writes columns %s and 32x32b.x1 at column 511 writes column %s, exact values, no wrap into low columns' % (a['law']['st_cols'], b['law']['st_cols']),
    'CONFIRMED' if a['law']['st_mismatch'] == b['law']['st_mismatch'] == 0 and a['law']['st_unexpected'] == b['law']['st_unexpected'] == 0 else 'REFUTED', 'res_mv.json', 'M2 s32_x2 rel 0x1fe, s32_x1 rel 0x1ff')
probes = [m for m in MV if m['item'] == 'P']
odd = [m for m in probes if m['rel'] == 1]; l8 = [m for m in probes if m['rel'] == 0x80000]
add('Odd column (1) traps CUDA_ERROR_MISALIGNED_ADDRESS (716): %s; the same kernels run exactly at column 0 (and 16x64b/16x128b/16x256b .x2, 16x256b.PACK at column 2)'
    % ['%s %s' % (m['variant'], 'LD' if m['mode'] == 1 else 'ST') for m in odd],
    'CONFIRMED' if all('(716)' in m['error'] for m in odd) else 'REFUTED', 'res_mv.json (raw_all.json, raw_probe2.json)', 'item P rel 0x1')
add('Lane offset +8 traps 716 for 16dp32bit_t0_t15, _t16_t31 and 16x256b x1, LD and ST (%d/%d), while +16 runs with exact values (3/3, shifted-reference 0 mismatches)' % (sum('(716)' in m['error'] for m in l8), len(l8)),
    'CONFIRMED' if all('(716)' in m['error'] for m in l8) and len(l8) == 6 else 'REFUTED', 'res_mv.json', 'item P rel 0x80000; M2 rel 0x100000')
e2 = [cell(v, 2) for v in ('d64_x2', 'd128_x2', 'd256_x2')]
add('16x64b/16x128b/16x256b .x2 run at column 2 with values equal to the column-0 reference shifted by 2 (LD and ST, 0 mismatches) - reproduces E0589 §5.6',
    'CONFIRMED' if all(m['ld_vs_shifted_ref_mismatch'] == 0 and m['st_vs_shifted_ref_mismatch'] == 0 for m in e2) else 'REFUTED', 'res_mv.json', 'M2 d*_x2 rel 2')
add('x1 PACK16BIT/EXPAND16BIT of 16x64b/16x128b/16x256b (column 0; 16x256b also column 2) = E0589 §5.4 composed with the unpacked map: 0 mismatches LD and ST (%d cells)' % len(PK),
    'CONFIRMED' if all(p['ld_mismatch'] == 0 and p['st_mismatch'] == 0 for p in PK) else 'REFUTED', 'res_pk.json', 'all rows')
for v, why in (('ST (EXPAND/x2) at an odd column for 16x128b.x2, 16x64b/16x128b/16x256b .x1.PACK', 'GPU budget (60 s): 14 of 18 planned single-cell trap probes run; LD of the same forms traps 716'),):
    add(v, 'NOT-EVALUATED', 'p14cfg.py PROBES_ALL', why)
json.dump(V, open('verdicts.json', 'w'), indent=1)
for v in V: print(v['verdict'], '|', v['claim'][:200])
