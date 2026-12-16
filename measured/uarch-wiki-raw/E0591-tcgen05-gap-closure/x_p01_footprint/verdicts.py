#!/usr/bin/env python3
"""verdicts.py: summarise res_p01.json into summary_p01.json and verdicts.json (claim, verdict, file, cell)."""
import json, sys
sys.path.insert(0, '.')
res = json.load(open('res_p01.json'))
G = {g['name']: g for g in res}
V, S = [], {}
def v(claim, verdict, cell, file='res_p01.json', **kw):
    V.append(dict(claim=claim, verdict=verdict, file=file, cell=cell, **kw))

# ---- item 1: full-footprint gate ----
tot = dict(cells=0, passed=0)
per = {}
for g in res:
    if g['grp'] != 'S': continue
    if not g['ok']: per[g['name']] = dict(error=g['error']); continue
    cs = [c for c in g['cells'] if not c.get('negctl')]
    neg = [c for c in g['cells'] if c.get('negctl')][0]
    rmin = {}
    for c in cs:
        for k, x in c['rival_bad_words'].items():
            if x is not None: rmin[k] = min(rmin.get(k, 10 ** 9), x)
    per[g['name']] = dict(cells=len(cs), passed=sum(c['passed'] for c in cs),
                          kinds=sorted({c['kind'] for c in cs}), Ms=sorted({c['M'] for c in cs}), Ns=sorted({c['N'] for c in cs}),
                          lanes_written={str(M): sorted({c['lanes_written'] for c in cs if c['M'] == M}) for M in (64, 128)},
                          written_outside_max=max(c['written_outside'] for c in cs),
                          cols_written_ok=all(c['cols_written'] == [0, c['N'] - 1] for c in cs),
                          rival_min_bad_words=rmin,
                          negctl=dict(kind=neg['kind'], M=neg['M'], N=neg['N'], nmma=2, passes_2mma_model=neg['passed'],
                                      bad_vs_1mma_model=neg['bad_vs_1mma_model']))
    tot['cells'] += len(cs); tot['passed'] += per[g['name']]['passed']
S['item1_footprint'] = dict(total=tot, per_item=per)
ok_all = tot['passed'] == tot['cells'] and all('error' not in p for p in per.values())
v('Full-footprint value gate at N%16==8 (N=8,24,...,248; 1-CTA, unique-valued B, sentinel in all 256 dumped cols): D[:, :N] equals the '
  'reference on the M-specific lane map and every other (lane, col) of the 128x256 dump keeps the sentinel, for bf16/f16/tf32/e4m3/e5m2/e2m1 '
  'SS+TS at M64+M128, mxf8/mxf4/nvf4 SS+TS at M128, s8/u8 SS+TS at M64+M128 N8/N24', 'CONFIRMED' if ok_all else 'REFUTED',
  'S_* items, all non-negctl cells', passed=tot['passed'], cells=tot['cells'])
v('Negative controls: the nmma=2 cell of every S item fails the 1-MMA expectation (bad_vs_1mma 3040-3072 words) and passes the 2-MMA model; '
  'host rivals (footprint N-8, footprint N+8, column shift by 1) each mismatch every real cell',
  'CONFIRMED' if all(p.get('negctl', {}).get('bad_vs_1mma_model', 0) > 0 and p['negctl']['passes_2mma_model'] and min(p['rival_min_bad_words'].values()) > 0
                     for p in per.values() if 'error' not in p) else 'REFUTED', 'S_* negctl cells + rival_bad_words')
for name, kinds, what in (('S_o2_ts', 'mxf4', 'mxf4 TS (UTCOMMA 2X, tmem A) at M128 and N%16==8 (never run before) is legal and value-exact'),
                          ('S_h_ts', 'f16', 'f16 TS-A layout = the bf16 rule (column a + k//2, even k in bits [0:16)); A read from TMEM (smem A poisoned 0x44)'),
                          ('S_i_ts', 's8', 's8 TS-A layout = u8 rule (column a + k//4, byte k%4), M64 and M128 N8/N24'),
                          ('S_q_ts', 'e5m2,e2m1', 'e5m2 TS (byte per element) and e2m1 TS (code in bits [2:6)) at M64/M128, all 16 N%16==8'),
                          ('S_q_ss', 'e5m2,e2m1', 'e5m2/e2m1 SS (chunk16 for e2m1) at M64/M128, all 16 N%16==8 (previously only N16/64/256)'),
                          ('S_h_ss', 'f16,tf32', 'f16/tf32 SS at M64/M128 and N%16==8 >= 40 legal and value-exact')):
    p = per[name]
    kk = kinds.split(',')
    cs = [c for c in G[name]['cells'] if not c.get('negctl') and c['kind'] in kk]
    v(what, 'CONFIRMED' if cs and all(c['passed'] for c in cs) else 'REFUTED', f'{name}: kinds {kinds}', cells=len(cs), passed=sum(c['passed'] for c in cs))

# ---- item 1b: gen/ timing cells one per item ----
GEN = {'G_q_ss_e4m3_N40': dict(cy=42.0, single_done=121.0, bad=0, v0=46240.0, src='gen/res_fmt_ss.json q_ss e4m3 M128 N40 (grouped item)'),
       'G_o4_ts_nvf4_N24': dict(cy=12.0, single_done=84.0, bad=0, v0=92480.0, src='gen/res_fmt_ts.json o4_ts nvf4 M128 N24 (grouped item)')}
gs = {}
for n, ref in GEN.items():
    c = G[n]['cells'][0]
    gs[n] = dict(now={k: c.get(k) for k in ('cy', 'single_done', 'bad', 'v0')}, gen=ref,
                 identical=all(c.get(k) == ref[k] for k in ('cy', 'single_done', 'bad', 'v0')),
                 rung_done_med=c.get('rung_done_med'), ladder_mma=c.get('ladder_mma'))
S['item1_gen_sample'] = gs
v('gen/ timing cells re-run one cell per item (no earlier cell in the item can leave stale D): cy, single_done, bad, v0 identical to the grouped gen/ values',
  'CONFIRMED' if all(x['identical'] for x in gs.values()) else 'REFUTED', 'G_q_ss_e4m3_N40, G_o4_ts_nvf4_N24')

# ---- 7a ----
a = {n: (G[n]['ok'], G[n].get('error', '')[:120]) for n in G if n.startswith('A_hws')}
ctl = {n: [dict(kind=c['kind'], N=c['N'], sparse=c['sparse'], sel=c['sel'], passed=c['passed']) for c in G[n]['cells']] for n in G if n.startswith('A_ctl')}
S['item7a'] = dict(risky=a, controls=ctl)
all715 = all((not ok) and '(715)' in e for ok, e in a.values())
ctl_ok = all(c['passed'] for l in ctl.values() for c in l)
v('Sparse .ws N256 traps 715 in every variant tried (bf16 SS, bf16 TS, tf32 SS, bf16 SS sparse selector 1; M128), while the same variants at N128 '
  'and dense .ws N256 (SS and TS) run value-exact on the full .ws footprint: the trap is specific to sparse x .ws x N256',
  'CONFIRMED' if all715 and ctl_ok else 'REFUTED', 'A_hws_* (one cell per item) + A_ctl_hws_ss, A_ctl_hws_ts')

# ---- 7b ----
b = G['B_E0038_v0']
S['item7b'] = dict(ok=b['ok'], cell={k: b['cells'][0].get(k) for k in ('passed', 'bad_words', 'lanes_written', 'cols_written', 'written_outside', 'tim')} if b['ok'] else b.get('error'))
v("E0038's idesc 0x04020010 (f16 M64 N8) with smem-descriptor version 0 (A and B) runs without hang or trap and is value-exact (64 rows on lanes L%32<16, cols 0..7, sentinel elsewhere): "
  "descriptor version 0 does not reproduce E0038's hang", 'CONFIRMED' if b['ok'] and b['cells'][0]['passed'] else 'REFUTED', 'B_E0038_v0')

# ---- 7c ----
c7 = {n: (G[n]['ok'], G[n].get('error', '')[:120]) for n in G if n.startswith('C_')}
S['item7c'] = c7
v('mxf4nvf4 idesc M field: M128 idesc with bit 24 or 26 set (nvf4) or bit 24 set (mxf4) traps 715, and so does the dense bf16 control (bit 24: M=144 under the 5-bit field). '
  'A trap does not separate a 5-bit M>>4 field (M=144/192 illegal) from a 2-bit (M>>7)<<27 field with checked reserved bits 24-26; no cell RAN, so the 2-bit-field reading is not supported',
  'NOT-EVALUATED', 'C_nvf4_bit24, C_nvf4_bit26, C_mxf4_bit24, C_bf16_bit24 (all 715)')

# ---- 7d ----
t = {}
for n in ('T_mxf8_ts', 'T_mxf4_ts_N16', 'T_mxf4_ts_N8'):
    for c in G[n]['cells']:
        t[f"{c['kind']}_N{c['N']}"] = dict(N=c['N'], kind=c['kind'], cy=c['cy'], single_done=c['single_done'], single_min=c['single_min'], bad=c['bad'],
                                           law_74=74 + c['N'] / 2, law_72=72 + c['N'] / 2, ladder_mma=c['ladder_mma'], rung_done_med=c['rung_done_med'],
                                           rung_issue_med=c['rung_issue_med'], rung_done_cta0_reps=c['rung_done_cta0_reps'], resid=c['resid'], icpt=c['icpt'])
S['item7d'] = t
hit74 = sum(1 for x in t.values() if x['single_done'] == x['law_74']); hit72 = sum(1 for x in t.values() if x['single_done'] == x['law_72'])
v(f'Block-scaled TS single-MMA latency branch single_done = 74 + N/2 at N>=136 holds out of sample for mxf8 TS (16 N, 136..256 step 8) and mxf4 TS (16 N): {hit74}/{len(t)} exact '
  f'(rival 72 + N/2: {hit72}/{len(t)})', 'CONFIRMED' if hit74 == len(t) else 'REFUTED', 'T_mxf8_ts, T_mxf4_ts_N16, T_mxf4_ts_N8', file='res_p01.json / summary_p01.json item7d')
hitcy = sum(1 for x in t.values() if x['cy'] == x['N'] / 2)
v(f'Block-scaled TS throughput cy/MMA = N/2 at N136..256 incl. N%16==8 (mxf8, mxf4): {hitcy}/{len(t)}; all gates bad 0', 'CONFIRMED' if hitcy == len(t) and all(x['bad'] == 0 for x in t.values()) else 'REFUTED',
  'T_* cells')
json.dump(S, open('summary_p01.json', 'w'), indent=1)
json.dump(V, open('verdicts.json', 'w'), indent=1)
for x in V: print(x['verdict'], '|', x['claim'][:150], '|', x['cell'])
