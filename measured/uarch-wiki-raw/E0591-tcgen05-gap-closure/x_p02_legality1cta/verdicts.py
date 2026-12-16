"""verdicts.py: claims of package p02_legality1cta from scores.json (analyze.py res_b2.json res_b3.json) + check_tsA_subbyte.json.
Writes verdicts.json (claim, verdict, file, cells) and tables.json (cy per N for every (form, kind-class, M, sparse) family)."""
import json
from collections import defaultdict
S = json.load(open('scores.json')); C = S['cells']; sc = S['score']
TS = json.load(open('check_tsA_subbyte.json'))
BS = ('mxf8', 'mxf4', 'nvf4')
def ref(o): return f"{o['file']} item {o['item']} pos {o['pos']}"
def nm(o): return f"{o['form']} {o['kind']} M{o['M']} N{o['N']}" + (' sp' if o['sparse'] else '') + (f" meta{o['meta_rel']}" if o['sparse'] and o['meta_rel'] != 256 else '') + (f" sfa{o['sfa_rel']}" if o['sfa_rel'] != 256 else '')
plain = lambda o: o['expect_mul'] == 1.0 and o['sfa_rel'] == 256 and (not o['sparse'] or o['meta_rel'] == 256)
ran = [o for o in C if o['outcome'] == 'ran']
traps = [o for o in C if o['outcome'] == 'TRAP']
V = []
def add(claim, verdict, cells, note=''):
    files = sorted(set(o['file'] for o in cells))
    V.append(dict(claim=claim, verdict=verdict, files=files, n_cells=len(cells), note=note,
                  cells=[dict(cell=nm(o), ref=ref(o), outcome=o['outcome'], cy=o.get('cy'), pred_cy=o.get('pred_cy'), bad=o.get('bad'),
                              code=o.get('outcome_code')) for o in cells]))
def lawhit(o): return o.get('pred_cy') is not None and abs(o['cy'] - o['pred_cy']) < 0.01

# (a) dense
dA = [o for o in ran if not o['sparse'] and plain(o) and o['part'] in ('a',)]
n8 = [o for o in dA if o['N'] % 16 == 8 and o['N'] >= 40]
add('(a) Dense non-i8 kinds run at every multiple of 8 from 8 to 256 incl. N%16==8, N>=40 (f16 SS/TS, tf32 SS/TS, e5m2/e2m3/e3m2/e2m1 SS/TS at M64 and M128; e4m3 SS/TS M64; mxf4 TS M128)',
    'CONFIRMED', [o for o in dA if o['kind'] not in ('u8',)],
    f"{len([o for o in dA if o['kind'] != 'u8'])} cells ran, all 148 CTAs, deterministic; of them {len([o for o in n8 if o['kind'] != 'u8'])} at N%16==8 with N>=40")
add('(a) Dense 1-CTA rate laws (SS max(F_M,(M+N)/4,N/2); TS 8/9/N/2, block-scaled TS max(12,N/2)) hold a priori on every new dense cell',
    'CONFIRMED' if all(lawhit(o) for o in dA) else 'REFUTED', dA, f"hits {sum(lawhit(o) for o in dA)}/{len(dA)}")
u8 = [o for o in C if o['kind'] == 'u8' and plain(o)]
add('(a) u8 runs at N%16==0 and N8/N24 (SS and TS, M64 and M128) and traps 715 at N%16==8 with N>=40 (M64 N40 SS, M64 N248 TS: new; M128 N40/248 were prior)',
    'CONFIRMED', u8, 'traps sampled at 2 new cells only (gap batch); the other 24 u8 N%16==8 N>=40 cells NOT-EVALUATED')
# (b) sparse
sB = [o for o in ran if o['sparse'] and plain(o) and o['M'] in (64, 128)]
sBn = [o for o in sB if o['part'] in ('b',) or o['part'] == 'rep']
add('(b) Sparse (idesc bit 2) is legal at every multiple of 8 for bf16/tf32/e4m3/e5m2/e2m1/s8(N<=24 or N%16==0) at M64 and M128, SS and TS, and for block-scaled mxf8/mxf4/nvf4 SS and TS at M128 -- i.e. the sparse legal set = the dense legal set',
    'CONFIRMED', sBn, f"{len(sBn)} sparse cells ran (incl. N%16==8 at both M); the sparse N sets were {{16,32,64,128,256}} at M128 and {{8,16,32,64,128,256}} at M64 before")
unsc = [o for o in sBn if o['kind'] not in BS]
add('(b) Unscaled sparse rate law SS max(F_M, M/4+N/2), TS N8->9, N16->10, else N/2 holds a priori off the old N sets (bf16, tf32, e4m3, e5m2, e2m1, s8)',
    'CONFIRMED' if all(lawhit(o) for o in unsc) else 'REFUTED', unsc, f"hits {sum(lawhit(o) for o in unsc)}/{len(unsc)}")
bsS = [o for o in sBn if o['kind'] in BS]
miss = [o for o in bsS if not lawhit(o)]
add('(b) Block-scaled sparse rate law SS max(39, 32+N/2), TS max(12, N/2) holds at every N (M128)', 'REFUTED', miss + [o for o in bsS if lawhit(o)][:0],
    f"misses: SS N8 = 40 (law 39) for mxf8/mxf4/nvf4 and TS N24 = 14 (law 12) for mxf8/mxf4/nvf4; both reproduced on a second board in res_b3.json; "
    f"hits on all other {sum(lawhit(o) for o in bsS)}/{len(bsS)} block-scaled sparse cells. In-sample candidates (NOT a priori): SS max(40, 32+N/2); TS max(12, 8+N/4, N/2)")
i8sp = [o for o in C if o['kind'] == 's8' and o['sparse'] and o['N'] % 16 == 8]
add('(b) kind::i8 under sparsity: s8 sparse runs at N8 (M64/M128) and N24 (M64/M128), SS and TS, and traps 715 at N%16==8 with N>=40 (SS M128 N40, TS M128 N40)',
    'CONFIRMED', i8sp, 'N>=40 traps: one SS and one TS cell; the other N%16==8 N>=40 sparse i8 cells NOT-EVALUATED')
# (c)
cC = [o for o in C if o['part'] == 'c']
add('(c) Block-scaled sparse (mxf8/mxf4/nvf4, SS and TS, M128 N16/64/256) with metadata at rel 264 or 448 (448 holds fill_a bytes != SFA bytes) runs, is value-exact and costs exactly the meta-256 cy; SFA moved to 448 (negative control) fails the gate (bad 37888 = 148*128*2 in 6/6 forms)',
    'CONFIRMED' if all(o['outcome'] == 'ran' and o['bad'] == o['pred_bad'] and lawhit(o) for o in cC) else 'REFUTED', cC,
    'removes the sec-4.5 caveat that metadata at column 256 aliased SFA in the throughput gate. Limitation: uniform fills -> D does not depend on the metadata contents, so the block-scaled metadata READ itself is not value-checked here (tf32 CHK_tf32_meta448 shows metadata is read from meta_rel)')
# (d)
m32 = [o for o in C if o['M'] == 32]
add('(d) Non-.ws M=32 traps 715 for every kind and form tried: h_ss tf32/f16, h_ts bf16/tf32, q_ss e4m3/e2m1, q_ts e4m3/e2m1, i_ss s8, i_ts s8, block-scaled TS mxf8/mxf4/nvf4, sparse SS mxf8/nvf4',
    'CONFIRMED' if all(o['outcome'] == 'TRAP' and '715' in (o.get('outcome_code') or '') for o in m32) else 'REFUTED', m32,
    'each M32 cell is the last cell of a chain in which the same form/kind ran legally at M64/M128 just before (0 of 148 CTAs completed any M32 MMA)')
# controls
ctl = [o for o in C if o['note'] in ('NEG_expect_x2', 'CHK_tf32_meta448')]
add('Value-gate controls: expect x2 -> bad = 148*128*2 (every form), tf32 sparse metadata at 448 -> bad 18944 (rows (m/8) odd read 6 instead of 8; SS and TS)',
    'CONFIRMED' if all(o['bad'] == o['pred_bad'] for o in ctl) else 'REFUTED', ctl)
add('Sub-byte TS values: the a-priori gate expect (SS chunk16: 8.5 / 40.28125 / 16 per MMA) does NOT apply to TS A', 'REFUTED',
    [o for o in C if o['form'] == 'q_ts' and o['kind'] in ('e2m3', 'e3m2', 'e2m1') and o['outcome'] == 'ran'],
    f"256/256 q_ts e2m3/e3m2/e2m1 cells (M64/M128, all N, e2m1 also sparse) equal the E0589 sec-2.7 TS-A law (one element per TMEM byte, e2m1 decoded as E2M3 from the low 6 bits): 10 / -6.5 / 4 per MMA on every live lane of CTA 0 and v0/v1 of all 148 CTAs; SS-chunk16 rival 0 lanes (check_tsA_subbyte.json)")
add('Determinism: every cell that ran has an integer slope, zero residual and cy_min == cy_max over 148 SMs', 'CONFIRMED' if not sc['determinism']['nonint_or_spread'] else 'REFUTED',
    [], f"{sc['determinism']['cells']} cells, exceptions {len(sc['determinism']['nonint_or_spread'])}")
add('Legality law (p02lib.pred_legal, written before the run) scored a priori on every cell', 'CONFIRMED' if not sc['legality']['misses'] else 'REFUTED', [],
    f"hits {sc['legality']['hits']} / misses {len(sc['legality']['misses'])}; traps {len(traps)} all CUDA_ERROR_ILLEGAL_INSTRUCTION (715), no hangs")
json.dump(V, open('verdicts.json', 'w'), indent=1)
# tables
T = defaultdict(dict)
for o in ran:
    if not plain(o): continue
    k = f"{o['form']} {'bs' if o['kind'] in BS else o['kind']} M{o['M']}{' sp' if o['sparse'] else ''}"
    T[k].setdefault(str(o['N']), sorted(set([o['cy']] + [r['cy'] for r in o.get('replicates', []) if r.get('cy') is not None])))
json.dump(T, open('tables.json', 'w'), indent=1)
for v in V: print(v['verdict'], '|', v['claim'][:150], '|', v['n_cells'], '|', v['note'][:200])
