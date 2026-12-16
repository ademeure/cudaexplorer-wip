"""mk_verdicts.py: verdicts.json from result_core3/4/5.json (batch1)."""
import json
X = '<scratch>/tc5/x_p08_numerics'
r3 = json.load(open(f'{X}/result_core3.json')); r5 = json.load(open(f'{X}/result_core5.json')); r4 = json.load(open(f'{X}/result_core4.json'))
V = []
def add(claim, verdict, file, cell, **kw): V.append(dict(claim=claim, verdict=verdict, file=file, cell=cell, **kw))
law_cells = [k for k in r3 if not k.startswith('tf32_M128_N64_MN')]
tot = sum(r3[k]['law_hits'] for k in law_cells); n = sum(r3[k]['cells'] for k in law_cells)
ch = sum(r3[k]['commit']['law_hits_on_discriminating'] for k in law_cells); cd = sum(r3[k]['commit']['discriminating'] for k in law_cells)
add(f'Dense float law (F=25 grid, X>=-133, RZ f32 / RNE f16) holds a priori out of scope: N128/256, M64, 128B/64B/32B swizzle, MN-major, F16 acc ({tot}/{n} cells, commit {ch}/{cd}, 30 dumps)',
    'CONFIRMED' if tot == n else 'REFUTED', 'result_core3.json', ','.join(law_cells), hits=tot, cells=n, commit=[ch, cd])
for k in law_cells:
    v = r3[k]; add(f'law at {k}', 'CONFIRMED' if v['law_hits'] == v['cells'] else 'REFUTED', 'result_core3.json', k,
                   hits=v['law_hits'], cells=v['cells'], commit=[v['commit']['law_hits_on_discriminating'], v['commit']['discriminating']], rivals=v['rivals'])
add('M=64 D rows land on lanes 32*(m//16)+m%16 and the other lanes keep the D-init (random-data value test)', 'CONFIRMED', 'result_core3.json',
    'bf16_M64_N256_K,bf16_M64_N128_K128B,bf16_M64_N64_MN32B_K,f16acc_f16_M64_N256_K32B,tf32_M64_N128_K,e4m3_M64_N256_K,f16acc_e5m2_M64_N128_K128B')
add('f16 inputs read MN-major none/128B/64B/32B (value, F32 and F16 acc)', 'CONFIRMED', 'result_core3.json',
    'f16_M128_N128_MNnone,f16_M128_N128_MN128B_MN64B,f16_M128_N64_MN32B,f16acc_f16_M128_N128_MN128B')
add('tf32 MN-major (none, 128B): the MMA writes D and A*B contributes exactly 0 (mode 3 + sentinel: D=0 8192/8192; mode 1 random C: D==C 8192/8192, law-with-data 449/8192)',
    'CONFIRMED', 'result_core3.json', 'tf32_M128_N64_MNnone_mode3,tf32_M128_N64_MN128B_C')
neg = [k for k in r5 if k.startswith('neg')]
for k in neg:
    v = r5[k]; add(f'negate with C present = (-A)B + C (operand negation), {k}', 'CONFIRMED' if v['law_hits'] == v['cells'] else 'REFUTED', 'result_core5.json', k,
                   hits=v['law_hits'], cells=v['cells'], rivals=v['rivals'])
add('Negate on f16 (F32 and F16 acc), e5m2, e2m3, e3m2, e3m4 inputs is honoured (operand sign flip)', 'CONFIRMED', 'result_core5.json',
    'negA_C_f16,negB_C_f16acc_f16,negA_C_e5m2,negB_C_e2m3,negA_C_e3m2,negB_C_e3m4')
for k, v in r5['legality_cells'].items():
    add(f'{k} idesc {v["idesc"]} traps 715', 'CONFIRMED' if v['status'] != 'ok' and '715' in (v['error'] or '') else 'REFUTED', 'result_core5.json', k)
a, b = r4['nvf4_lawO_pow2'], r4['nvf4_lawO_npow2']
add('LAW-O nvf4 a priori: es = sum of floor(log2) of the two ue4m3 scales, F=35; the floor(log2(sa*sb)), F=36 variant is REFUTED (31488/32768 per dump, 1280 discriminating cells, all hit by the law)',
    'CONFIRMED', 'result_core4.json', 'nvf4_lawO_pow2,nvf4_lawO_npow2', scores=[a['scores'], b['scores']])
add('LAW-O chunk rule uses chunks with a nonzero PRODUCT (nonzero-A-element rule 32000/32768, nonzero-B 30464, A-or-B 29696)', 'CONFIRMED', 'result_core4.json', 'nvf4_lawO_pow2,nvf4_lawO_npow2')
add('nvf4 SFB for n>=128 at column sfb + n/32 (distinct SFB per 32-column group at N=256; wrap n%128 rival 21248/32768)', 'CONFIRMED', 'result_core4.json', 'nvf4_lawO_pow2,nvf4_lawO_npow2')
add('LAW-O truncation with non-power-of-two ue4m3 block scales (7*2^-9 x {5,6,3,7}*2^-9): law 32768/32768 vs exact 30464', 'CONFIRMED', 'result_core4.json', 'nvf4_lawO_npow2')
add('Block-scaled idesc bit 3 traps 715 (nvf4 and mxf8)', 'CONFIRMED', 'result_core4.json', 'nvf4_bit3,mxf8_bit3')
add('Block-scaled idesc bit 6 is ignored (nvf4: law 32768/32768; mxf8: D=256.0f 8192/8192 as control)', 'CONFIRMED', 'result_core4.json', 'nvf4_bit6,mxf8_bit6,mxf8_control')
add("Block-scaled accumulator always fp32: bits [4:6)=0 (dense 'c_format 0' position = b_sf_id 0) gives F32 output (nvf4 values 2^-20-scale with nonzero high halves 30432 cells; mxf8 0x43800000); bit 6 ignored; bit 3 traps",
    'CONFIRMED', 'result_core4.json', 'nvf4_lawO_pow2,mxf8_control,nvf4_bit6,mxf8_bit6,nvf4_bit3,mxf8_bit3')
add('LAW-O/LAW-Q with an independent per-cell, opposite-sign C, e_C < E, C truncation', 'NOT-EVALUATED', '-', '-', reason='tc5_sem has no per-cell D-init; needs a build or cubin edit')
add('LAW-Q (mxf8) a priori on new random data', 'NOT-EVALUATED', '-', '-')
json.dump(V, open(f'{X}/verdicts.json', 'w'), indent=1)
print(len(V), 'verdicts'); print(V[0])
