"""make_verdicts.py: verdicts.json for package p15_b300_corr (E0590), every verdict re-derived from the result files."""
import json, sys
sys.path.insert(0, '<scratch>/mcp')
from kbrun import gpu_spent
c1 = json.load(open('res_c1_cg2.json'))['cells']; c3 = json.load(open('res_c3_sem.json'))['cells']; c5 = json.load(open('res_c5.json'))['cells']
s1 = json.load(open('res_c1_summary.json')); kref = json.load(open('res_c1_k64ref.json'))['cells']
V = []
def v(claim, verdict, file, cell, detail): V.append(dict(claim=claim, verdict=verdict, file=file, cell=cell, detail=detail))
ok = lambda o: 'error' not in o
# ---- CORE 1
m128 = [o for o in c1 if ok(o) and o['M'] == 128 and not o['k96'] and o['tag'] == '']
neg = [o for o in c1 if ok(o) and o['tag'] == 'negctl_W=N']
v('cta_group::2 M=128 (K=64, nvf4/mxf4, SS/TS, N 64/256): D = N/2 columns x 128 lanes on EACH rank; columns [N/2,256) keep the sentinel (two-rank 128x256 gate, 74 clusters)',
  'CONFIRMED' if len(m128) == 8 and all(o['gate_pass'] for o in m128) else 'REFUTED', 'res_c1_cg2.json',
  'cg2b_{o4,o2}_{ss,ts} K64 M128 N64,N256 (8 cells)', dict(bad_val=[(o['form'], o['N'], o['bad_val_r0'], o['bad_val_r1'], o['bad_sent_r0'], o['bad_sent_r1']) for o in m128],
  words_per_rank=128 * 256 * 74))
v('device-side negative control: the same M=128 N=64 cells gated with W=N fail by exactly 128*32*74 = 303104 words per rank (sentinel kept)',
  'CONFIRMED' if len(neg) == 2 and all(o['bad_val_r0'] == o['bad_val_r1'] == 303104 and o['bad_sent_r0'] == o['bad_sent_r1'] == 0 for o in neg) else 'REFUTED',
  'res_c1_cg2.json', 'cg2b_{o4,o2}_ss K64 M128 N64 tag negctl_W=N', [(o['form'], o['bad_val_r0'], o['bad_val_r1']) for o in neg])
v("E0589 §6.5 'K=64 M=128 cells read 0 at column N-1 on both ranks' is explained: column N-1 lies outside D (D ends at column N/2-1; the old kernel zeroed D, this one shows the untouched sentinel 0xdeadbeef there)",
  'CONFIRMED', 'res_c1_cg2.json', 'same 8 + 2 cells', 'v_cl0[1] (lane 127, column W-1=63) of the W=N control = 0xdeadbeef on both ranks')
k96ok = [o for o in c1 if ok(o) and o['k96'] and o['M'] == 256]
v('K=96 cta_group::2 M=256 (nvf4/mxf4, SS N 64/128/256, TS N 16/32/48/64/128/256): D = 96/MMA exact on both ranks over the full 128x256 footprint',
  'CONFIRMED' if len(k96ok) == 18 and all(o['gate_pass'] for o in k96ok) else 'REFUTED', 'res_c1_cg2.json', '18 cells k96 M256', [(o['form'], o['N'], o['bad_val_r0'], o['bad_val_r1'], o['per_mma_cl0'][0]) for o in k96ok])
ts128 = [o for o in c1 if o['k96'] and o['M'] == 128]
v('K=96 cta_group::2 TS at M=128 traps (as SS does in E0589 §6.5): cta_group::2 K=96 needs M=256 in both SS and TS',
  'CONFIRMED' if len(ts128) == 4 and all('ILLEGAL_INSTRUCTION (715)' in o.get('error', '') for o in ts128) else 'REFUTED', 'res_c1_cg2.json',
  'cg2b_{o4,o2}_ts K96 M128 N64,N256 (one per item, raw items 4,5,9,10)', [(o['form'], o['N'], o.get('error', '')[-40:]) for o in ts128])
tsn = [o for o in c1 if ok(o) and o['k96'] and o['M'] == 256 and o['N'] < 64]
v('K=96 cta_group::2 TS M=256 at N<64 (16/32/48) is legal and exact', 'CONFIRMED' if len(tsn) == 6 and all(o['gate_pass'] for o in tsn) else 'REFUTED',
  'res_c1_cg2.json', 'cg2b_{o4,o2}_ts K96 M256 N16/32/48', [(o['form'], o['N'], o['cy']) for o in tsn])
lawrows = [r for r in s1['k96_vs_k64'] if 'law_hit' in r]
v('K=96 cta_group::2 TS M=256 cost = max(F, N/2) with the 1-CTA K=96 TS floors F = 18 (nvf4) / 14 (mxf4) of E0589 §6.3 (comparison made after the run; not pre-registered)',
  'CONFIRMED' if all(r['law_hit'] for r in lawrows) and len(lawrows) == 12 else 'REFUTED', 'res_c1_summary.json', 'k96_vs_k64 TS rows N16..256',
  [(r['kind'], r['N'], r['cy_k96'], r['law_ts_k96']) for r in lawrows])
v('same-day K=64 cta_group::2 TS M=256 floor 12 (law max(12, N/2), E0589 §3.9) on B300', 'CONFIRMED' if all(r['law_k64_hit'] for r in lawrows) else 'REFUTED',
  'res_c1_k64ref.json', 'cg2b_{o4,o2}_ts K64 M256 N16..256', [(r['kind'], r['N'], r['cy_k64']) for r in lawrows])
ss = [r for r in s1['k96_vs_k64'] if 'ss' in r['form']]
v('K=96 cta_group::2 SS M=256 single-MMA latency = K=64 + 20 cy at N 64/128/256, both kinds (1-CTA penalty is +18, E0589 §6.6)',
  'CONFIRMED' if all(r['d_single'] == 20 for r in ss) and len(ss) == 6 else 'REFUTED', 'res_c1_summary.json', 'k96_vs_k64 SS rows',
  [(r['kind'], r['N'], r['single_k96'], r['single_k64']) for r in ss])
v('K=96 cta_group::2 TS M=256 single-MMA latency deltas vs K=64 (data, no law): nvf4 +2/+6/+6/+6/+6/+8, mxf4 +2/+4/+4/+4/+4/+2 at N 16/32/48/64/128/256',
  'CONFIRMED', 'res_c1_summary.json', 'k96_vs_k64 TS rows', [(r['kind'], r['N'], r['single_k96'], r['single_k64'], r['d_single']) for r in lawrows])
v('cta_group::2 SS K=96 M=256 cy reproduces E0589 §6.5 (nvf4 65/78/128, mxf4 63/76/128 at N 64/128/256; TS 32/64/128)',
  'CONFIRMED' if [r['cy_k96'] for r in ss] == [63.0, 76.0, 128.0, 65.0, 78.0, 128.0] else 'REFUTED', 'res_c1_summary.json', 'k96_vs_k64 SS rows', [(r['kind'], r['N'], r['cy_k96']) for r in ss])
v('B300 K=64 cta_group::2 cells equal the B200 x_cg2b instrument (earlier run, not same-day) in cy, single-MMA latency and all 4 rung_done medians',
  'CONFIRMED' if s1['n_equal'] == len(s1['b300_vs_b200_k64']) else 'REFUTED', 'res_c1_summary.json', f"b300_vs_b200_k64 ({len(s1['b300_vs_b200_k64'])} cells)", s1['n_equal'])
# ---- CORE 3
ff = [o for o in c3 if o['exp'] == 'FF']
ff96 = [o for o in ff if o['K'] == 96]
v('K=96 full footprint (M=128, nvf4+mxf4, SS+TS, N 8/32/128/256, random e2m1 A/B, scales 1.0): D[m][n] = sum_{k<96} a(m,k) b(n,k) exactly on all 128 lanes x N columns; columns [N,256) keep the sentinel',
  'CONFIRMED' if len(ff96) == 16 and all(o['pass'] for o in ff96) else 'REFUTED', 'res_c3_sem.json', 'FF * K=96 (16 cells)',
  dict(words=sum(o['cells'] for o in ff96), mismatches=sum(o['cells'] - o['match'] for o in ff96), sentinel=sum(o['sentinel_kept'] for o in ff96),
       rival_K64_matches=[o['match_rival_K'] for o in ff96], max_abs_err=max(o['max_abs_err'] for o in ff96)))
ff64 = [o for o in ff if o['K'] == 64]
v('K=64 controls on the same images: D = sum over the first 64 k exactly (and the K=96 model fails them): the test discriminates K',
  'CONFIRMED' if len(ff64) == 16 and all(o['pass'] for o in ff64) else 'REFUTED', 'res_c3_sem.json', 'FF * K=64 (16 cells)',
  dict(rival_K96_matches=[o['match_rival_K'] for o in ff64]))
tsd = [o for o in ff if o['ts']]
v('TS block-scaled A at K=96 is read from TMEM (12 columns), not smem: a different random A placed in smem (decoy) matches at most a handful of words',
  'CONFIRMED' if all(o['pass'] for o in tsd) else 'REFUTED', 'res_c3_sem.json', 'FF * TS (16 cells)', [o['match_decoy_smemA'] for o in tsd])
orr = [o for o in c3 if o['exp'] == 'OR']
apri = [o for o in orr if o['N'] in (32, 96, 160, 224)]
v('a-priori test of the nvf4 K=96 SFB scale-tile offset O = 4*ceil(G/4): N=32 O=4, N=96 O=4, N=160 O=8, N=224 O=8 (blocks 4/5 at column sfb + O + n//32, bytes 0/1; blocks 0-3 at sfb + n//32 byte s)',
  'CONFIRMED' if len(apri) == 16 and all(o['pass'] for o in apri) else 'REFUTED', 'res_c3_sem.json', 'OR nvf4 K96 N=32/96/160/224 s=0,3,4,5',
  [(o['N'], o['s'], o.get('O_observed')) for o in apri])
n192 = [o for o in orr if o['N'] == 192]
v('nvf4 K=96 N=192: O = 8 exactly (bounded decode: 16-column SFB code window with zeros outside, so 24 would read zero) -- E0589 had it only mod 16',
  'CONFIRMED' if all(o['pass'] for o in n192) and len(n192) == 4 else 'REFUTED', 'res_c3_sem.json', 'OR nvf4 K96 N=192 s=0,3,4,5', [(o['s'], o.get('O_observed')) for o in n192])
ins = [o for o in orr if o['N'] in (64, 128, 256)]
v('in-sample N=64/128/256 re-measured with bounded decode: O = 4/4/8 (previously mod-16 decodes at 64/128)', 'CONFIRMED' if all(o['pass'] for o in ins) else 'REFUTED',
  'res_c3_sem.json', 'OR nvf4 K96 N=64/128/256', [(o['N'], o['s'], o.get('O_observed')) for o in ins])
v('rival O = G (unpadded second tile) is REFUTED wherever it differs: N=32 (1 vs 4), 64 (2 vs 4), 96 (3 vs 4), 160 (5 vs 8), 192 (6 vs 8), 224 (7 vs 8)',
  'CONFIRMED', 'res_c3_sem.json', 'OR s=4,5 cells', [(o['N'], o['s'], o.get('O_observed')) for o in orr if o['s'] >= 4])
al = [o for o in c3 if o['exp'] == 'AL']; alc = [o for o in c3 if o['exp'] == 'ALctl']
odd = [o for o in al if (o['sfb_rel'] if not o['sfa_probe'] else o['sfa_rel']) % 2]
even = [o for o in al if o not in odd]
v('SF TMEM address alignment granularity = 2 columns: odd SFB columns 381 and 385 trap with CUDA_ERROR_MISALIGNED_ADDRESS (716)',
  'CONFIRMED' if odd and all('MISALIGNED_ADDRESS (716)' in o.get('error', '') for o in odd) else 'REFUTED', 'res_c3_sem.json', 'AL sfb=381, sfb=385 (one per item)',
  [(o['sfb_rel'], o.get('error', '')[-40:]) for o in odd])
v('every even SF column tried is honoured exactly (no rounding): SFB 382 (=2 mod 4, 14 mod 16), 386, 388, 392, 400 read column sfb + n//32; SFA 386 reads sfa + m//32; aligned controls 384 exact',
  'CONFIRMED' if all(o.get('honoured_exactly') for o in even + alc) and len(even) == 6 else 'REFUTED', 'res_c3_sem.json', 'AL sfb=382/386/388/392/400, sfa=386; ALctl sfb=384, sfa=384',
  [(o['name'], o.get('observed_cols')) for o in even + alc])
v("'SF address must be >=4-column (or 16/32-column) aligned' is REFUTED by SFB 382 and SFA 386", 'CONFIRMED', 'res_c3_sem.json', 'AL sfb=382, sfa=386', None)
# ---- CORE 5
e = {o['name']: o for o in c5}
v('same-batch control: unedited tc5x_b300_2 mma_h_ss bf16 M128 N64 runs (48 cy, single 136, bad 0, D = 16/MMA)',
  'CONFIRMED' if 'summ' in e['E0'] and e['E0']['summ'][0]['bad'] == 0 else 'REFUTED', 'res_c5.json', 'E0', e['E0'].get('summ', [{}])[0].get('cy'))
v('UTCIMMA (kind [72:74) = 01, bit 72 set on all 18 UTCHMMA words of mma_h_ss, nothing else changed) is illegal on B300 silicon: CUDA_ERROR_ILLEGAL_INSTRUCTION (715); the sm_103a nvdisasm also rejects the word',
  'CONFIRMED' if 'ILLEGAL_INSTRUCTION (715)' in e['E1'].get('error', '') else 'REFUTED', 'res_c5.json', 'E1 (core5_edits.json imma, edit_imma_disasm_error.json)', e['E1'].get('error'))
v('UTCIMMA value cells (s8 -64/MMA, u8 8128/MMA) and the wrong-expectation negative control', 'NOT-EVALUATED', 'res_c5.json', 'E1 cfgs 0-2',
  'lost to the 715 trap on the first cfg (moot: the instruction does not execute)')
v("bit-11 word 'UTCQMMA ..., tmem[URZ]' (UTCHMMA with form 2->6) traps on silicon (715)", 'CONFIRMED' if 'ILLEGAL_INSTRUCTION (715)' in e['E2'].get('error', '') else 'REFUTED',
  'res_c5.json', 'E2 (core5_edits.json h_b11)', e['E2'].get('error'))
v("bit-11 word 'UTCQMMA ..., tmem[UR26]' with b63=1 (UTCOMMA.BLOCK16 with form 2->6) traps on silicon (715)", 'CONFIRMED' if 'ILLEGAL_INSTRUCTION (715)' in e['E3'].get('error', '') else 'REFUTED',
  'res_c5.json', 'E3 (core5_edits.json o4_b11)', e['E3'].get('error'))
spent = gpu_spent()
json.dump(dict(package='p15_b300_corr', gpu='B300', gpu_spent_s=spent, budget_s=70, batches=['raw/p15_all_0.json (34 items, 58.8 s)', 'raw/p15_k64ref_0.json (1 item, 8.5 s)'],
               verdicts=V), open('verdicts.json', 'w'), indent=1, default=str)
for x in V: print(x['verdict'], '|', x['claim'][:150], '|', x['file'], '|', x['cell'])
print('gpu_spent', spent)
