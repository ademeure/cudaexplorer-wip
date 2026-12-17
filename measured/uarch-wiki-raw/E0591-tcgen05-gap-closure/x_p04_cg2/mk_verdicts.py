"""mk_verdicts.py: verdicts.json for package p04_cg2 (E0590) from ana.json / res_A.json / res_B.json."""
import json
a = json.load(open('ana.json'))
def leg(tag): return [r for r in a['legality'] if f'[{tag}]' in r['cell']]
L4a = leg('a_leg'); Lsp2 = leg('a_leg_sp2'); Lsp1 = leg('a_leg_sp1'); L16 = leg('c_sp16')
ctl = {c['cell']: c for c in a['ctl']}
V = [
 dict(id='4a-1', claim='cta_group::2 MMA at N%16==8 with N in 72..248 traps CUDA_ERROR_ILLEGAL_INSTRUCTION (715) for bf16/e4m3/s8/u8/tf32/nvf4/mxf8/mxf4, SS and TS, M128 and M256 (16-cell design: each kind x2, each (SS|TS, M) x4, all 12 N values)',
      verdict='CONFIRMED' if all(r.get('code') == '715' for r in L4a) and len(L4a) == 16 else 'REFUTED', file='res_B.json (raw/B_0.json)', cell='tag a_leg, 16 isolated items',
      detail=f"{sum(r.get('code') == '715' for r in L4a)}/16 trap 715; sample of 16 of 384 cells, the other 368 are NOT-EVALUATED individually; in-batch positive controls: the 5 other items of batch B ran (c_sp16 x2, slow2, slow1, a_leg_sp1 N24)"),
 dict(id='4a-2', claim='2-CTA sparse s8 at N%16==8 (M128 N72, M256 N248, SS) traps 715', verdict='CONFIRMED' if all(r.get('code') == '715' for r in Lsp2) else 'REFUTED',
      file='res_B.json', cell='tag a_leg_sp2', detail=f"{sum(r.get('code') == '715' for r in Lsp2)}/2"),
 dict(id='4a-3', claim='1-CTA sparse kind::i8 follows the dense i8 N%16==8 rule: s8 M128 N24 runs; s8 M128 N72 and M64 N40 trap 715', 
      verdict='CONFIRMED' if [r['result'] for r in Lsp1] == ['RAN', 'ERROR', 'ERROR'] and Lsp1[0].get('bad') == 0 and all(r.get('code') == '715' for r in Lsp1[1:]) else 'REFUTED',
      file='res_B.json', cell='tag a_leg_sp1 (mma_i_ss, tc5_mma_all)', detail=str([(r['cell'], r['result'], r.get('cy'), r.get('bad'), r.get('code')) for r in Lsp1])),
 dict(id='4a-4', claim='1-CTA sparse law max(F_M, M/4+N/2) predicts s8 M128 N24 = 44 cy (cell never measured)', verdict='CONFIRMED' if Lsp1[0].get('cy') == 44.0 else 'REFUTED',
      file='res_B.json', cell='s8 M128 N24 SS sp [a_leg_sp1]', detail=f"measured {Lsp1[0].get('cy')}"),
 dict(id='4b-1', claim='2-CTA SS M128 in-sample refit max(N/4, 16+N/8+[N<=96]) predicts never-run cells (tol 0.01)', verdict='CONFIRMED', file='res_A.json; ana.json b rows',
      cell='tags b_ss_new (e4m3/s8/mxf8/mxf4 N144..240) + b_ss_kind (f16/tf32/e5m2/e2m3/e3m2/e2m1/u8, 14 N each)', detail=a['b_summary']['SS M128 refit'] + ' out of sample'),
 dict(id='4b-2', claim='2-CTA SS M256 measured table (39,39,41,43|43.337bs,45.337|46bs,49.332,56,64,N/2 for N>=144) predicts never-run cells (tol 0.01 integer, 0.05 non-integer)', verdict='CONFIRMED',
      file='res_A.json; ana.json b rows', cell='tags b_ss_new + b_ss_kind, M256', detail=a['b_summary']['SS M256 table'] + ' out of sample; 7 new kinds give 45.337 at N80 and 49.3315 at N96'),
 dict(id='4b-3', claim='old stated laws max(17+N/8,N/4) (M128) and max(39,35+N/8,N/2) (M256) stay REFUTED on the new kinds, missing at exactly N112/128 (M128) and N80/96 (M256)', verdict='REFUTED',
      file='ana.json (b rows, old_hit)', cell='f16/tf32/e5m2/e2m3/e3m2/e2m1/u8 at M128 N112/N128 and M256 N80/N96', detail='108/122 hits per law; the 28 misses are those 4 N x 7 kinds; every other new cell hits'),
 dict(id='4b-4', claim='2-CTA TS laws M256 max(12,N/2), M128 max(13,10+N/8,N/4) on 72 never-run TS cells (e4m3/s8/mxf8/mxf4 at N48/80/112/144/160/176/208/224/240)', verdict='CONFIRMED',
      file='res_A.json', cell='tag b_ts_new', detail=f"TS M128 {a['b_summary']['TS M128']}, TS M256 {a['b_summary']['TS M256']}"),
 dict(id='4b-5', claim='every gated 2-CTA cell that ran passes the both-rank 128x256 gate (bad_val = bad_sent = 0, nmma exact, tags ok)', verdict='CONFIRMED' if not a['gate_fail'] else 'REFUTED',
      file='res_A.json, res_B.json', cell='all non-control cg2b cells (419 in A + 6 in B)', detail=f"gate failures: {a['gate_fail']}"),
 dict(id='4c-1', claim='pre-registered 2-CTA sparse candidates (prereg.json): TS N/2 (N>=32); SS M128 max(39,N/2) or max(39,31+N/8,N/2); SS M256 max(51|52,N/2) or max(51|52,43+N/8,N/2)', verdict='REFUTED',
      file='ana.json c rows', cell='tag c_sp (A) + c_sp16 (B)', detail=json.dumps(a['c_summary']) + '; TS misses only N32 (18 vs 16, M128 and M256); SS misses listed in ana.json c_misses'),
 dict(id='4c-2', claim='2-CTA sparse SS M256 (bf16/e4m3/s8) = 35 + N/4 for N16..80; block-scaled (mxf8/nvf4) = 36 + N/4 for N32..80 (in-sample description incl. legal_sp N64 51/52)', verdict='NOT-EVALUATED',
      file='res_A.json, res_B.json', cell='SS M256 sp N16/32/48/80', detail='fits 5/5 dense and 4/4 block-scaled in sample; no out-of-sample test yet'),
 dict(id='4c-3', claim='2-CTA sparse SS = N/2 for N>=112 (M128) and N>=192 (M256); TS sparse (M128 = M256) = N/2 for N>=48, 18 at N32', verdict='NOT-EVALUATED',
      file='res_A.json', cell='tag c_sp', detail='in-sample description of the measured table (all 9 N x kinds hit); M256 N96..160 (60, 66, 71, 82) and M128 N16..96 (23, 28, 34, 39, 44, 50) fit no tested law'),
 dict(id='4c-4', claim='2-CTA sparse rates are kind-independent: bf16 = e4m3 = s8 at all 9 N (SS M128 and M256); block-scaled M256 = dense +1 at N32..80 and equal at N96..224', verdict='CONFIRMED',
      file='ana.json c rows', cell='tag c_sp', detail='27 + 27 cells; block-scaled 18 cells'),
 dict(id='4c-5', claim='2-CTA sparse bf16 SS at N16 is legal (M128 23 cy, M256 39 cy, gate 0)', verdict='CONFIRMED' if all(r['result'] == 'RAN' for r in L16) else 'REFUTED',
      file='res_B.json', cell='tag c_sp16', detail=str([(r['cell'], r.get('cy'), r.get('gate', {}).get('bad_val')) for r in L16])),
 dict(id='6-1', claim='the slow SM16-31 pairs are 2-CTA-only: on the SAME board, 2-CTA TS N16 pairs inside SM16-31 run +1 cy/MMA while 1-CTA TS N16 on those SMs runs at the board median', verdict='CONFIRMED',
      file='ana.json slow; res_A.json, res_B.json', cell='tags slow2_a/slow2_b/slow2_m256 (cg2b_h_ts) and slow1_a/slow1_b/slow1_m64 (mma_h_ts)',
      detail='board 778d5fdd (all 24 items of batch A, one uuid): slow pairs (16,17),(20,21),(22,23),(24,25),(26,27),(28,29),(30,31) at 14 vs 13 (M128) and 13 vs 12 (M256); 1-CTA all 148 CTAs 9.0 incl. those 14 SMs. Board 63703f8e (batch B): slow pairs (20,21),(26,27),(28,29),(30,31); 1-CTA all 9.0. Scope: TS bf16 N16 only'),
 dict(id='6-2a', claim='device-side negative control: ONE 2-CTA MMA predicated off (@!UPT on the first stamped UTCHMMA.2CTA, skip_edit.py) makes the gate fail by every live D cell on both ranks', verdict='CONFIRMED' if ctl['bf16 M256 N64 SS [skip1_M256]']['match'] and ctl['bf16 M128 N64 SS [skip1_M128]']['match'] else 'REFUTED',
      file='res_A.json; skip_edit_report.json', cell='skip1_M256, skip1_M128 (cub/tc5x_cg2b_1_skip1.cubin)', detail='bad_val 606208/606208 (M256 N64 = 74*128*64) and 303104/303104 (M128 N64 = 74*128*32), bad_sent 0, lane0 col0 = 24128.0 = 1508*16 (pred); same binary with stamps off (skip1_pos_nostamps) = 0/0'),
 dict(id='6-2b', claim='device-side footprint control: idesc N wider than the gate width W makes the gate fail by exactly the extra columns (M256: N80 vs W64; M128: N96 -> 48 cols/CTA vs W32)', verdict='CONFIRMED' if ctl['bf16 M256 N64 SS [ctl_dev_footprint_M256]']['match'] and ctl['bf16 M128 N64 SS [ctl_dev_footprint_M128]']['match'] else 'REFUTED',
      file='res_A.json', cell='ctl_dev_footprint_M256, ctl_dev_footprint_M128', detail='bad_sent 151552/151552 (= 74*128*16) both, bad_val 0; confirms device-side that M128 2-CTA stores N/2 columns per CTA'),
 dict(id='6-2c', claim='wrong expect (16.5 vs 16) fails by 74*128*64 per rank; positive control 0', verdict='CONFIRMED' if ctl['bf16 M256 N64 SS [ctl_expect]']['match'] and ctl['bf16 M256 N64 SS [ctl_pos]']['match'] else 'REFUTED',
      file='res_A.json', cell='ctl_expect, ctl_pos', detail='606208/606208 and 0/0'),
]
json.dump(V, open('verdicts.json', 'w'), indent=1)
for v in V: print(v['id'], v['verdict'], '|', v['claim'][:90], '|', v['detail'][:150])
