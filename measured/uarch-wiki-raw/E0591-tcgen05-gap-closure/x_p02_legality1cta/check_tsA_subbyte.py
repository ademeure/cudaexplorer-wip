"""check_tsA_subbyte.py: the q_ts sub-byte cells failed the a-priori gate (which used the SS chunk16 expects 8.5/40.28125/16).
Re-gate them against the E0589 sec 2.7 TS-A law (one element per TMEM byte; e2m3/e3m2 from the low 6 bits; e2m1 DECODED AS E2M3 from
the low 6 bits): A = 1.0 (0x08 e2m3), 1.0 (0x0c e3m2), 0.25 (0x02 read as e2m3) for all 32 k; B in smem = chunk16 groups
[1,-0,0,.25] / [1,-2,0,.1875] / [1,0] -> per-MMA 10, -6.5, 4. Checks every live lane of CTA 0 (dump, both columns) and v0/v1 of all CTAs."""
import sys, json
sys.path.insert(0, '.')
from runb import item_words
from p02lib import GRID, f32, cell_base
plan = json.load(open('plan2.json')); raw = json.load(open('raw_b2.json'))
LAW = {'e2m3': 1.0 * (1 - 0 + 0 + 0.25) * 8, 'e3m2': 1.0 * (1 - 2 + 0 + 0.1875) * 8, 'e2m1': 0.25 * 16}
# rival (the a-priori SS chunk16 expect) for the negative side
SSX = {'e2m3': 8.5, 'e3m2': 40.28125, 'e2m1': 16.0}
out = []
for p in plan['items']:
    r = raw['results'][p['item']]
    st, W = item_words(r, 1); _, Dm = item_words(r, 2)
    for ci, m in enumerate(p['cells']):
        if m['form'] != 'q_ts' or m['kind'] not in LAW: continue
        want = LAW[m['kind']] * plan['nmma']; rival = SSX[m['kind']] * plan['nmma']
        live = range(128) if m['M'] == 128 else [t for t in range(128) if t % 32 < 16]
        lanes = [(f32(Dm[(ci * 128 + t) * 2]), f32(Dm[(ci * 128 + t) * 2 + 1])) for t in live]
        bo, cl, ns = cell_base(p['layout'], ci)
        ctav = [(f32(W[bo + 64 * (b * ns + cl) + 61]), f32(W[bo + 64 * (b * ns + cl) + 62])) for b in range(GRID)]
        ok_l = sum(a == want and b == want for a, b in lanes); ok_c = sum(a == want and b == want for a, b in ctav)
        riv = sum(a == rival and b == rival for a, b in lanes)
        out.append(dict(item=p['item'], pos=ci, kind=m['kind'], M=m['M'], N=m['N'], sparse=m['sparse'], law_total=want,
                        cta0_lanes_match=ok_l, cta0_lanes=len(lanes), ctas_match=ok_c, rival_ss_chunk16_lanes=riv))
tot = len(out); full = sum(o['cta0_lanes_match'] == o['cta0_lanes'] and o['ctas_match'] == GRID for o in out)
print('cells', tot, 'all lanes and all 148 CTAs equal the sec-2.7 TS-A value:', full, '| rival (SS chunk16) lane matches:', sum(o['rival_ss_chunk16_lanes'] for o in out))
from collections import Counter
print(Counter((o['kind'], o['M'], o['sparse']) for o in out))
json.dump(dict(law=LAW, rival=SSX, cells=out, n=tot, full_match=full), open('check_tsA_subbyte.json', 'w'), indent=1)
