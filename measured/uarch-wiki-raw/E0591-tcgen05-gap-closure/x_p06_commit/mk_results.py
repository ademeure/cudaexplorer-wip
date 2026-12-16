"""mk_results.py: compose result_p06.json (per-rung ladders, laws) and verdicts.json from res_p06_b1.json (+ res_p06b.json if present)."""
import json, os
F1 = 'res_p06_b1.json'
R = json.load(open(F1)); C = R['cells']
A = json.load(open('ana_p06.json'))
V = json.load(open('verdicts_auto.json'))
def add(claim, verdict, file, cell, detail): V.append(dict(claim=claim, verdict=verdict, file=file, cell=cell, detail=detail))
res = dict(source=F1, artifact=R['artifact'], cubin_sha=R.get('cubin_sha'), submission=R['submission'], core1={}, core2={}, core4={})

# ---------------- CORE 1 per-rung tables + extra laws
XALLOC = {'h_ss_M128N256': [196, 296, 396, 496, 875, 896, 896, 896], 'h_ss_M128N64': [100, 120, 140, 160, 240, 315, 315, 315],
          'h_ss_M64N64': [84, 88, 92, 96, 112, 144, 208, 235]}     # README §5.12 table (x_alloc/res_al2_cm_B2.json), k = 1,2,3,4,8,16,32,64
for key, d in A['core1'].items():
    ks = sorted(d['rungs'], key=int)
    rung = {int(k): dict(t0_to_arrive=d['rungs'][k]['total'], commit_to_arrive=d['rungs'][k]['commit_to_arrive'],
                         utcbar_issue_stall=d['rungs'][k]['issue_stall'], mma_issue=d['rungs'][k]['mma_issue'],
                         spread_total=[d['rungs'][k]['total_min'], d['rungs'][k]['total_max']], cta0_reps_t1t0_t2t1_t3t2_t3t0=d['rungs'][k]['cta0_reps'])
            for k in ks}
    kk = sorted(rung)
    loop_cy = rung[2]['mma_issue'] - rung[1]['mma_issue']
    growth = [rung[kk[i + 1]]['commit_to_arrive'] - rung[kk[i]]['commit_to_arrive'] for i in range(3)]   # k 1->2->3->4
    cta = [rung[k]['commit_to_arrive'] for k in kk]
    plateau = cta[-1] if cta[-1] == cta[-2] == cta[-3] else None
    res['core1'][key] = dict(form=d['form'], kind=d['kind'], M=d['M'], N=d['N'], mma_cy_readme=d['mma_cy'], T1=d['T1'], loop_issue_cy=loop_cy,
                             law_residual=d['law_residual'], plateau_commit_to_arrive=plateau,
                             plateau_k=[k for k in kk if rung[k]['commit_to_arrive'] == plateau],
                             issue_stall_plateau=rung[kk[-1]]['utcbar_issue_stall'], rungs=rung, bad=d['bad'])
    cell = f'core1 cm_{d["form"]} {key}'
    ok = all(g == d['mma_cy'] - loop_cy for g in growth)
    add(f'{key}: commit->arrive grows by (MMA_cy - loop issue cy) = {d["mma_cy"]} - {loop_cy} per extra MMA for k = 1..4', 'CONFIRMED' if ok else 'REFUTED', F1, cell, dict(growth=growth))
    add(f'{key}: commit->arrive plateaus (equal at the three largest k = 64,128,256)', 'CONFIRMED' if plateau is not None else 'REFUTED', F1, cell,
        dict(commit_to_arrive=dict(zip(kk, cta)), issue_stall=dict(zip(kk, [rung[k]['utcbar_issue_stall'] for k in kk]))))
    if key in XALLOC:
        mine = [rung[k]['commit_to_arrive'] for k in (1, 2, 3, 4, 8, 16, 32, 64)]
        add(f'{key}: x_alloc commit->arrive table (README §5.12, k=1..64) reproduced exactly by an independent build', 'CONFIRMED' if mine == XALLOC[key] else 'REFUTED',
            F1, cell, dict(mine=mine, x_alloc=XALLOC[key], T1_mine=d['T1'], T1_x_alloc={'h_ss_M128N256': 223, 'h_ss_M128N64': 127, 'h_ss_M64N64': 111}[key]))

# ---------------- CORE 2
c2 = {}
for si, s in enumerate(C['core2_mc']['steps']):
    for ri, row in enumerate(s['rows']):
        name = 'M%dN%d_mask%d_%s' % (row['M'], row['N'], row['mask'], 'mc')
        c2.setdefault(name, dict(cell=f'core2_mc steps[{si}]', rows=[]))['rows'].append(row)
for row in C['core2_nomc']['steps'][0]['rows']:
    c2['M256N64_nomulticast'] = dict(cell='core2_nomc steps[0]', rows=[row])
for name, g in c2.items():
    rung = {}
    for row in g['rows']:
        for k, L in row['lat'].items():
            p = lambda x: x['p50'] if x else None
            rung[int(k)] = dict(mma_issue=p(L['mma_issue']), commit_issue=p(L['commit_issue']), commit_to_own_bar=p(L['commit_to_own_bar']),
                                commit_to_back_roundtrip=p(L['commit_to_back_roundtrip']),
                                t0_to_own_arrival=(p(L['mma_issue']) + p(L['commit_issue']) + p(L['commit_to_own_bar'])) if p(L['commit_to_own_bar']) is not None else None,
                                spread_own=[L['commit_to_own_bar']['min'], L['commit_to_own_bar']['max']] if L['commit_to_own_bar'] else None,
                                cl0_reps_t1t0_tct1_t2tc_t3tc=L['cl0_reps'])
    res['core2'][name] = dict(cell=g['cell'], rungs=rung, r0_ok=[r['r0_ok'] for r in g['rows']], r1_ok=[r['r1_ok'] for r in g['rows']],
                              bad=[(r['bad0'], r['bad1']) for r in g['rows']], nclusters=[r['nclusters'] for r in g['rows']])
    if 'mc' in name and 'mask3' in name:
        N = int(name.split('N')[1].split('_')[0]); cy = {64: 43, 256: 128}[N]
        ks = sorted(k for k in rung if k >= 1)
        T1 = rung[1]['t0_to_own_arrival']
        resid = {k: rung[k]['t0_to_own_arrival'] - (T1 + (k - 1) * cy) for k in ks}
        add(f'2-CTA M256N{N} UTCBAR.2CTA.MULTICAST mask 3: issuer t0->own arrival = T1 + (k-1)*{cy} (README §3.9 cy) within 3 cy, k = {ks}',
            'CONFIRMED' if all(abs(r) <= 3 for r in resid.values()) else 'REFUTED', F1, g['cell'], dict(T1=T1, residuals=resid))
        rt = {k: rung[k]['commit_to_back_roundtrip'] - rung[k]['commit_to_own_bar'] for k in sorted(rung)}
        add(f'2-CTA M256N{N} mask 3: peer round trip (commit -> peer observes -> remote arrive -> issuer observes) minus issuer own arrival is k-independent',
            'CONFIRMED' if max(rt.values()) - min(rt.values()) <= 3 else 'REFUTED', F1, g['cell'], dict(roundtrip_minus_own=rt))
res['core2']['cg2_error_rows'] = {n: dict(error=C[n]['error'], ok=C[n]['ok']) for n in C if n.startswith('cg2err')}
add('the 5 gen/res_cg2.json cg2_o4_ss ERROR rows (nvf4) follow the MMA shape', 'NOT-EVALUATED', F1, '-', 'no 2-CTA block-scaled c2 kernel was built; only the 5 cg2_h_ss rows were re-run')

# ---------------- CORE 4
s0 = C['core4_safe']['steps'][0]['cbt']; s1 = C['core4_safe']['steps'][1]['cbt']
Aa = s0['A']
iss = {U: Aa[str(U)]['issue'][0]['p50'] for U in (16, 32, 64)}
spread = {U: [(x['min'], x['max']) for x in Aa[str(U)]['issue']] for U in (16, 32, 64)}
drain = {U: Aa[str(U)]['drained'][0]['p50'] - iss[U] for U in (16, 32, 64)}
slope = (iss[64] - iss[16]) / 48
res['core4']['a_stream'] = dict(issue_cy=iss, spread_per_rep=spread, final_commit_after_stream_arrives=drain, slope_cy_per_utcbar=slope,
                                stamped32_med=Aa['stamped_32']['stamps_med'], stamped32_cta0=Aa['stamped_32']['cta0'],
                                stamped_final_arrival=Aa['stamped_32']['final_arrival'])
add('(a) unrolled back-to-back UTCBAR [sink] (no loop tail) costs 4.0 cy each: U = 16/32/64 issue in 66/130/258 cy on all 148 SMs, 3 reps',
    'CONFIRMED' if slope == 4.0 and all(a == b for v in spread.values() for a, b in v) else 'REFUTED', F1, 'core4_safe steps[0] A', res['core4']['a_stream'])
B0, B1 = s0['B'], s1['B']
dist = {int(d): dict(issue=v['issue'][0]['p50'], arrive=v['arrive'][0]['p50'], issue_r1=v['issue'][1]['p50'], arrive_r1=v['arrive'][1]['p50'],
                     issue_spread=[v['issue'][0]['min'], v['issue'][0]['max']]) for d, v in B0['dist'].items()}
res['core4']['b_forwarding'] = dict(mode0_replica=[x['p50'] for x in B0['mode0_replica']], mode6_replica=[x['p50'] for x in B0['mode6_replica']],
                                    swapped_order_mode0=[x['p50'] for x in B1['mode0_replica']], swapped_order_mode6=[x['p50'] for x in B1['mode6_replica']],
                                    distance_sweep=dist, distance_sweep_swapped_step={int(d): (v['issue'][0]['p50'], v['arrive'][0]['p50']) for d, v in B1['dist'].items()})
add('(b) cbt mode 0 (57 cy) and mode 6 (49 cy) empty-commit times reproduce (replicas, all 148 SMs, both reps)',
    'CONFIRMED' if res['core4']['b_forwarding']['mode0_replica'] == [57, 57] and res['core4']['b_forwarding']['mode6_replica'] == [49, 49] else 'REFUTED',
    F1, 'core4_safe steps[0] B replicas', res['core4']['b_forwarding'])
add('(b) the 57-vs-49 gap is not a first-commit-in-kernel effect (order swapped in step 1 gives the same values)',
    'CONFIRMED' if res['core4']['b_forwarding']['swapped_order_mode0'] == [57, 57] and res['core4']['b_forwarding']['swapped_order_mode6'] == [49, 49] else 'REFUTED',
    F1, 'core4_safe steps[1] B replicas', None)
law = all(v['issue'] == max(16, d + 4) for d, v in dist.items()); c45 = sorted(set(v['arrive'] - v['issue'] for v in dist.values()))
add('(b) R2UR->UTCBAR distance: UTCBAR issue (from a CS2R before the R2UR) = max(16, d + 4) for d = 0..24 NOPs, i.e. the barrier UR must be ~12 cy old; '
    'commit->observed arrival is a constant 45 cy for every d', 'CONFIRMED' if law and c45 == [45] else 'REFUTED', F1, 'core4_safe steps[0] B distance sweep',
    dict(sweep=dist, arrive_minus_issue=c45))
Cc = s0['C']
res['core4']['c_two_commit'] = Cc
c = lambda n: Cc[n]
pred = {'MMA_CB_CB_count1': ([1], [0]), 'MMA_CB_count1': ([0], [1]), 'MMA_CB_CB_count2': ([0], [1]), 'CB_CB_count1_noMMA': ([1], [0])}
okall = all(c(n)['ok_wait_parity1'] == p1 and c(n)['ok_wait_parity0'] == p0 for n, (p1, p0) in pred.items())
add('(c) two-commit hang mechanism = two phase completions (parity aliasing): after MMA,CB,CB on a count-1 barrier a parity-1 wait passes at the first TRYWAIT and a '
    'parity-0 wait never completes (4 TRYWAITs); controls: MMA,CB (count 1) and MMA,CB,CB (count 2) give the opposite (parity 0 passes at once, parity 1 fails); '
    'CB,CB without MMA behaves like MMA,CB,CB', 'CONFIRMED' if okall else 'REFUTED', F1, 'core4_safe steps[0] C (4 sub-tests, 148 SMs each)',
    {n: dict(ok_p1=c(n)['ok_wait_parity1'], it_p1=c(n)['iters_parity1'], ok_p0=c(n)['ok_wait_parity0'], it_p0=c(n)['iters_parity0']) for n in pred})
same = all(c(n)['word_before'] == c(n)['word_after'] and c(n)['nchg']['max'] == 0 for n in pred)
add('(c) the 8-byte mbarrier word read with ld.volatile.shared shows phase / pending count after arrivals', 'REFUTED' if same else 'CONFIRMED', F1,
    'core4_safe steps[0] C word_before/word_after/nchg + mapping init3_after_1_arrive', dict(words={n: (c(n)['word_before'], c(n)['word_after'], c(n)['nchg']) for n in pred},
    ptx_arrive=(Cc['mapping']['init3'], Cc['mapping']['init3_after_1_arrive'], Cc['mapping']['init1'], Cc['mapping']['init1_after_1_arrive'])))
mp = Cc['mapping']; cnts = {'init1': 1, 'init2': 2, 'init3': 3, 'init5': 5, 'init42': 42, 'init1048575': 1048575}
enc = lambda n: '%08x_%08x' % ((((1 << 20) - n) & 0xfffff) << 11, (((1 << 20) - n) & 0xfffff) << 1)
add('(c) after mbarrier.inval + mbarrier.init, ld.volatile.shared of the word returns lo = ((2^20 - count) mod 2^20) << 1, hi = same << 11 (6 unique counts); it then never changes on arrivals',
    'CONFIRMED' if all(mp[k] == [enc(v)] for k, v in cnts.items()) else 'REFUTED', F1, 'core4_safe steps[0] C mapping', dict(mapping=mp, predicted={k: enc(v) for k, v in cnts.items()}))
res['core4']['d_multicast_nocluster'] = dict(mask1=dict(ok=C['core4_mcast_mask1']['ok'], error=C['core4_mcast_mask1']['error']),
                                             mask80000000=C['core4_mcast_mask80000000']['steps'][0])
add('(d) UTCBAR.MULTICAST mask 1 in a non-cluster launch traps CUDA_ERROR_ILLEGAL_INSTRUCTION (715)', 'CONFIRMED' if '715' in str(C['core4_mcast_mask1']['error']) else 'REFUTED',
    F1, 'core4_mcast_mask1', C['core4_mcast_mask1']['error'])
D = C['core4_mcast_mask80000000']['steps'][0]['cbt']['D']
add('(d) UTCBAR.MULTICAST mask 0x80000000 in a non-cluster launch does not trap and never arrives on the local barrier (8 TRYWAITs, bounded)',
    'CONFIRMED' if C['core4_mcast_mask80000000']['ok'] and D['ok'] == [0] else 'REFUTED', F1, 'core4_mcast_mask80000000', D)
add('every MMA of the cbt2 sections leaves D == 16.0 (overwrite) on all 128 lanes x cols 0/63 (value gate of the commit tests)',
    'CONFIRMED' if s0['bad'] == 0 and s0['d0'] == ['0x41800000'] else 'REFUTED', F1, 'core4_safe steps[0]', dict(bad=s0['bad'], d0=s0['d0']))

if os.path.exists('res_p06b.json'):
    import mk_results_b
    mk_results_b.add_b(V, res)
json.dump(res, open('result_p06.json', 'w'), indent=1, default=str)
json.dump(V, open('verdicts.json', 'w'), indent=1, default=str)
from collections import Counter
print(Counter(v['verdict'] for v in V))
for v in V[-20:]: print(v['verdict'], '|', v['claim'][:200])
