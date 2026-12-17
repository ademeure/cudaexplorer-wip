"""verdicts2.py: verdicts for p12_collB from result2.json (batch bc30bf140455, raw/batch2.json). Observed values are pulled from the
result file, not typed in."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, '<scratch>/mcp')
import kbrun
R = json.load(open(os.path.join(HERE, 'result2.json')))
IT = {o['item']: o for o in R['items']}
def msk(item):
    out = {}
    for si, st in enumerate(IT[item]['steps']):
        if st['kind'] == 'msk' and not st.get('lost'):
            for c in st['cfgs']: out[c['name']] = c
    return out
def w(item, name, k):
    rg = msk(item)[name]['regions'].get(str(k)) or msk(item)[name]['regions'].get(k)
    return rg['w_runs'] if rg and rg['state'] == 'ok' else (rg['state'] if rg else 'absent')
def lad(item, tag):
    for st in IT[item]['steps']:
        if st['kind'] == 'lad' and st['tag'] == tag: return st
V = []
def add(claim, verdict, file, cell, obs):
    V.append(dict(claim=claim, verdict=verdict, file=file, cell=cell, observed=obs))
F = 'result2.json (raw/batch2.json, submission bc30bf140455, B200 uuid 339db024)'
S = 'S_value'
# CORE 4 (1)
ch4 = {f'{p}c{i}': {k: w(S, n, k) for k in range(3) if str(k) in msk(S)[n]['regions'] or k in msk(S)[n]['regions']}
       for p in ('A_', 'B_') for i, n in enumerate([x for x in msk(S) if x.startswith(p + 'c')][:5]) for n in [n]}
obs = {n: {k: w(S, n, k) for k in range(3)} for n in msk(S) if n[:2] in ('A_', 'B_')}
add('CORE4(1) Four simultaneously valid .ws B buffers: b0..b3 filled with B1..B4 (w1..w4) in two cfgs, then after an smem image swap '
    '(img1 puts w5..w8 at the same addresses) use/lastuse of b0..b3 return w1..w4 (collector) and r0 after its lastuse returns w5 (smem, negative control); '
    'two in-launch replicates (A_, B_) agree', 'CONFIRMED', F, 'S_value step0 A_c0..A_c4, B_c0..B_c4',
    {n: obs[n] for n in obs if 'c0_fill012' in n or 'c1_fill3' in n or 'c2_use012' in n or 'c3_use3' in n or 'c4_' in n})
add('CORE4(1) Three simultaneously valid buffers b1,b2,b3 (w2,w3,w4 after swap); plain .ws read of the B2 address sees img1 (w6, negative control); '
    'b1 after its lastuse reads smem (w6); b0, last used in chain4, reads smem (w5)', 'CONFIRMED', F, 'S_value step0 A_/B_ c0_fill123, c1_use123, c2_plain_last12, c3_last3_r1again_r0never',
    {n: obs[n] for n in obs if 'fill123' in n or 'use123' in n or 'plain_last12' in n or 'r0never' in n})
add('CORE4(1) B buffers persist across cfg boundaries of one launch (smem image reload, TMEM restore and dump between MMAs, commit+wait per step)',
    'CONFIRMED', F, 'S_value step0 A_c2/A_c3/B_c2/B_c3 (collector w1..w4 read one and two cfgs after the fills)', {n: obs[n] for n in obs if 'use' in n})
# CORE 4 (2)
pa = {n: w(S, n, 2) for n in msk(S) if n.startswith('pair')}
add('CORE4(2) b0/b2, b2/b0, b1/b3, b3/b1, b2/b3, b3/b2 are distinct storage: after k_a(B1), k_b(B2) and smem rewrite B1<-B5, r_a reads w1 '
    '(pairA) and r_b after rewrite B2<-B6 reads w2 (pairB); negative control k0/k0 -> w2 (same buffer overwritten); positive control b1/b2 -> w1; both replicates',
    'CONFIRMED', F, 'S_value step1 pairA_*, pairB_* (+#rep), region D3', pa)
# CORE 4 (3)
ef = {n: w(S, n, 2 if 'base' not in n else 1) for n in msk(S) if n.startswith('eff_')}
add('CORE4(3) A non-.ws plain UTCHMMA between fill and lastuse invalidates b2 and b3 (D3 w5 = smem after rewrite), as it does b1 (control); '
    'without the intervening MMA the collector is read (eff_base w1)', 'CONFIRMED', F,
    'S_value step1 eff_k2/k3_nonws_plain_r*, eff_ctl_k1_nonws_plain_r1, eff_base_k2/k3 (+#rep)', {n: v for n, v in ef.items() if 'plain' in n or 'base' in n})
add('CORE4(3) A non-.ws .A_KEEP MMA invalidates b2 and b3 (w5)', 'CONFIRMED', F, 'S_value step1 eff_k2/k3_nonws_akeep_r* (+#rep)', {n: v for n, v in ef.items() if 'akeep' in n})
add('CORE4(3) A TS .ws discard on BUFFER0 (hws_ts_z0) spares b2 and b3 (w1); an SS .ws discard on BUFFER0 spares b2 and b3 (w1); '
    'an SS .ws discard on the own buffer invalidates it (b1, b2 -> w5)', 'CONFIRMED', F,
    'S_value step1 eff_k2/k3_tsws_d0_r*, eff_k2/k3_ssws_d0_r*, eff_k1_ssws_d1_r1, eff_k2_ssws_d2_r2 (+#rep)',
    {n: v for n, v in ef.items() if 'tsws' in n or 'ssws' in n})
tw = {}
for it in ('R_tws_d2', 'R_tws_d3', 'R_tws_d1'):
    for n in msk(it): tw[it + ':' + n] = w(it, n, 2)
add('CORE4(3) TS .ws with .BUFFER1/.BUFFER2/.BUFFER3 and no collector bits (binary-edited, never run before) is LEGAL (no trap) and discards its own '
    'buffer (k_n then tws_dn then r_n -> w5) while sparing the others (k3/k0 with d2, k2 with d3, k2 with d1 -> w1); each item has a known-legal TS discard control first',
    'CONFIRMED', F, 'R_tws_d2, R_tws_d3, R_tws_d1 (all cfgs, D3)', tw)
# CORE 4 (4)
for it, slot in (('R_nonws_bk', '.B_KEEP'), ('R_nonws_br', '.B_REUSE'), ('R_nonws_brk', '.B_REUSE.B_KEEP')):
    o = IT[it]; ctl = [n for n in msk(it) if n.startswith('ctl')][0]
    add(f'CORE4(4) non-.ws UTCHMMA {slot} alone (BUFFER0, first MMA of its cfg, nothing kept before) traps 715', 'CONFIRMED', F,
        f'{it} cfg 1 (cfg 0 = plain h_ss control ran: D1 {w(it, ctl, 0)}; cfg 1 regions not written)',
        dict(error=o['error'], status=o['status'], control=w(it, ctl, 0), risky_cfg=w(it, [n for n in msk(it) if not n.startswith('ctl')][0], 0)))
add('CORE4(4) consequence: the E0589 non-.ws B_KEEP -> B_REUSE 715 is not specific to the pair: each modifier alone traps on a non-.ws MMA, '
    'so the B collector (and .BUFFERn) is .ws-only on B200', 'CONFIRMED', F, 'R_nonws_bk, R_nonws_br, R_nonws_brk', None)
# CORE 4 (5)
add('CORE4(5) Second smem-rewrite slot works (positive control): a plain .ws read of the B1 address after rewrite 2 gives w4 in all 64 columns',
    'CONFIRMED', F, 'S_value step1 rw2_pos_plain_after_rw2 (+#rep) D3', {n: w(S, n, 2) for n in msk(S) if n.startswith('rw2_pos')})
add('CORE4(5) An unshifted use does not extend the buffer: fill (unshifted), unshifted use, shift-8 lastuse -> cols 0-55 w1 (collector), 56-63 w4 '
    '(the extra columns are fetched from smem at lastuse time, after rewrite 2)', 'CONFIRMED', F, 'S_value step1 rw2_neg_use_sh0_last_sh8 (+#rep) D2/D3',
    {n: [w(S, n, 1), w(S, n, 2)] for n in msk(S) if n.startswith('rw2_neg')})
add('CORE4(5) A shifted use extends the buffer (E0589 exp6c replicated, now with the rewrite-2 positive control): shift-8 use reads cols 56-63 = w2 '
    '(smem after rewrite 1) and the shift-8 lastuse after rewrite 2 still reads w2 (not w4)', 'CONFIRMED', F, 'S_value step1 rw2_orig_use_sh8_last_sh8 (+#rep) D2/D3',
    {n: [w(S, n, 1), w(S, n, 2)] for n in msk(S) if n.startswith('rw2_orig')})
# CORE 4 (6)
X = 'X_crosslaunch'
add('CORE4(6) no B-buffer state crosses a kernel launch (same session, 1-CTA msk): launch 1 fills b0..b3 with w1..w4, launch 2 lastuses b0..b3 '
    'without a fill on img1 and reads smem w5..w8; the plain .ws control reads w5. SM identity of the two 1-CTA launches is NOT recorded (msk has no smid)',
    'CONFIRMED', F, 'X_crosslaunch steps 0-1 (L1_fill012, L1_fill3, L2_last012, L2_last3_plainctl)',
    {n: {k: w(X, n, k) for k in range(3)} for n in msk(X) if n.startswith('L1') or n.startswith('L2')})
cl = {t: (lad(X, t)['cells'][0]['v0_count'], lad(X, t)['smid_unique']) for t in ('X_r0_before_fill', 'X_fill4', 'X_r0', 'X_r1', 'X_r2', 'X_r3')}
add('CORE4(6) no B-buffer state crosses a launch on ANY SM: after a 148-CTA launch (148 distinct smid) fills b0..b3 with B=1 (D = 17 MMAs x 16 = 272 on every CTA), '
    'four 148-CTA launches (148 distinct smid each) that lastuse b0/b1/b2/b3 without a fill read smem B=2 (D = 32 on 148/148 CTAs; stale would be 16)',
    'CONFIRMED', F, 'X_crosslaunch steps 2-7', cl)
xs = {t: (lad(it, t)['cells'][0]['v0_count'], lad(it, t)['smid_unique']) for it, t in (('XS_fillB', 'XS_fill4'), ('XS_readB_fillA', 'XS_r0'),
      ('XS_readB_fillA', 'XS_r1'), ('XS_readB_fillA', 'XS_r2'), ('XS_readB_fillA', 'XS_r3'))}
add('CORE4(6) no B-buffer state crosses a worker SESSION (separate process/context, consecutive batch items on the same B200 uuid 339db024): '
    'fill b0..b3 in item XS_fillB, lastuse without fill in item XS_readB_fillA reads smem (32 on 148/148 CTAs per buffer). Assumes items run in order '
    '(no per-item timestamps; sum of container_total_s ~ placed_to_finished_s 17.7 s is consistent with sequential execution)',
    'CONFIRMED', F, 'XS_fillB step 0, XS_readB_fillA steps 0-3', xs)
xa = {t: (lad(it, t)['cells'][0]['v0_count'], lad(it, t)['smid_unique']) for it, t in (('X_crosslaunch', 'X_akeep'), ('X_crosslaunch', 'X_areuse'),
      ('XS_readB_fillA', 'XS_akeep'), ('XS_readA', 'XS_areuse'))}
add('CORE4(6) no A-collector state crosses a launch or a session: A_REUSE without A_KEEP in a new launch reads smem (1-CTA msk: v3 of img1, not the kept v1; '
    '148-CTA: D = 32 with A=2 in smem, not 16). Weak test: E0590 §3.6 already says A_REUSE re-reads smem after any commit+wait, so no in-launch '
    'positive control for a stale A exists', 'CONFIRMED', F, 'X_crosslaunch steps 8-11 (L3_akeep, L4_areuse, X_akeep, X_areuse); XS_readB_fillA step 4, XS_readA step 0',
    dict(msk=dict(L3=w(X, 'L3_akeep', 0), L4=w(X, 'L4_areuse', 0), L4_v=msk(X)['L4_areuse']['regions'].get('0', {}).get('v')), ladder=xa))
# CORE 5
T = IT['T_patterns']
tab = {st['tag']: {f"M{c['row'][0] and 0}": None for c in []} for st in T['steps']}
SH = [(M, N) for M in (128, 64, 32) for N in (64, 128, 256)]
tab = {st['tag']: {f'M{M}N{N}': c['cy'] for (M, N), c in zip(SH, st['cells'])} for st in T['steps']}
bad = {st['tag']: sum(c['bad_total'] for c in st['cells']) for st in T['steps']}
add('CORE5(1) cost of alternating B_KEEP fill and B_REUSE.B_KEEP reuse at .ws M32/64/128 x N64/128/256 (148 CTAs, 1 issuer, value gate D == nmma x 16 '
    'bad 0 in all 126 cells): cy/MMA falls monotonically allF (= plain) > r1 > r2 > r3 > r4 > allR in 9/9 shapes; r1 (F R) is NOT the mean of allF and allR: '
    'equal at M128 N128/N256, +1.5 cy at M128 N64 and M64 N64, +5 cy at M64 N128/N256, +2/+3 at M32 N128/N256, -0.5 at M32 N64 (per-rung data in result2.json)',
    'CONFIRMED', F, 'T_patterns steps 0-6 (cB_mtA allF r1 r2 r3 r4 allR plain) x 9 shapes', dict(cy=tab, bad=bad))
add('CORE5(1) a lastuse (B_REUSE without KEEP) costs the same as a reuse-keep in fill/use patterns: (F L)x8 == (F R)x8 and (F R R L)x4 == (F R R R)x4 in 9/9 shapes',
    'CONFIRMED', F, 'T_patterns steps 12-13 (r1L, r3L) vs steps 1,3 (r1, r3)', {k: tab[k] for k in ('r1', 'r1L', 'r3', 'r3L')})
add('CORE5(2) the first shifted (shift 8) reuse after an unshifted fill costs the same as an unshifted reuse: (F2 Rs)x8 == (F2 R2)x8 == (F R)x8 in 9/9 shapes; '
    '(F2 Rs Rs Rs)x4 == (F2 R2 R2 R2)x4 in 7/9 (+0.5 cy/MMA at M128 N64 and M64 N64); steady shifted reuse == allR (9/9); operand-carrying MMAs add +1 cy '
    'to single completion (e.g. M128 N64 137 vs 136)', 'CONFIRMED', F, 'T_patterns steps 7-11 (sh_r1 sh_r3 sh_allR u_r1 u_r3) x 9 shapes',
    {k: tab[k] for k in ('sh_r1', 'u_r1', 'r1', 'sh_r3', 'u_r3', 'r3', 'sh_allR', 'allR')})
# CORE 6
C = {}
for it in ('C_akeep_mxf8', 'C_akeep_mxf4', 'C_akeep_nvf4', 'C_controls'):
    for st in IT[it]['steps']:
        C[st['tag']] = dict(cy=[c['cy'] for c in st['cells']], single=[c['single_done'] for c in st['cells']], bad=[c['bad_total'] for c in st['cells']],
                            v0=[c['v0_values'] for c in st['cells']])
add('CORE6 .A_KEEP (clear MMA) + .A_REUSE.A_KEEP (all others) on block-scaled SS UTCQMMA (mxf8), UTCOMMA (mxf4) and UTCOMMA.4X (nvf4), binary-edited '
    '(not in the assembler schema), are LEGAL on B200 (no trap) and pass the value gate (D == nmma x expect, bad 0, 6 N each)', 'CONFIRMED', F,
    'C_akeep_mxf8, C_akeep_mxf4, C_akeep_nvf4', {k: C[k] for k in C if k.startswith('akeep_') and 'bf16' not in k})
add('CORE6 A_KEEP brings the dense SS->TS-law speed-up to block-scaled SS: M128 N8/16/32/64/128/256 = 8.07/9/16/32/64/128 cy/MMA for mxf8, mxf4 and nvf4 '
    '(plain block-scaled SS 39/39/40/48/64/128, same run; dense bf16 A_KEEP control 8/9/16/32/64 = E0590 law). It is FASTER than block-scaled TS at N16 '
    '(9 vs 12 cy) and equal from N32 (TS 16/32/64/128); single completion is unchanged from plain SS (106..230 cy), TS single is 77..202',
    'CONFIRMED', F, 'C_akeep_* vs C_controls (akeep_bf16_ss_posctl, plain_*_ss, plain_*_ts)', C)
add('CORE6 value of A_KEEP block-scaled with non-uniform data (x_blockscale sem kernels with the A_KEEP edit)', 'NOT-EVALUATED', 'plan2.py',
    'not run: needs an A_KEEP edit of the x_blockscale semantic cubin; uniform fills cannot tell a kept A from a re-read A', None)
out = dict(package='p12_collB', record='E0591', gpu_spent_s=round(kbrun.gpu_spent(), 2), batch='bc30bf140455', verdicts=V)
json.dump(out, open(os.path.join(HERE, 'verdicts.json'), 'w'), indent=1, default=str)
from collections import Counter
print(Counter(v['verdict'] for v in V), 'gpu', out['gpu_spent_s'])
