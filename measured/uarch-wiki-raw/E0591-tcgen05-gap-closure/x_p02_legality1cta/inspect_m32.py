"""inspect_m32.py: per-CTA progress, bad counts and CTA-0 per-lane values of the last cells of the trapped items (raw_b2.json)."""
import sys, json, struct
from collections import Counter
sys.path.insert(0, '.')
from runb import item_words
from p02lib import GRID, f32, cell_base
plan = json.load(open('plan2.json')); raw = json.load(open('raw_b2.json'))
out = {}
for p in plan['items']:
    ii = p['item']; r = raw['results'][ii]
    if r.get('ok'): continue
    st, W = item_words(r, 1); st2, Dm = item_words(r, 2)
    n = len(p['cells'])
    for ci in (n - 2, n - 1):
        m, row = p['cells'][ci], p['rows'][ci]
        isint = row[14] & 1
        prog = []
        for b in range(GRID):
            bo, cl, ns = cell_base(p['layout'], ci)
            R = W[bo + 64 * (b * ns + cl): bo + 64 * (b * ns + cl) + 64]
            nl = sum(1 for k in range(24) if R[2 * k + 1]) ; ns = sum(1 for k in range(4) if R[49 + 2 * k])
            prog.append((nl, ns, R[60], R[61], R[62], R[63]))
        lanes = [(Dm[(ci * 128 + t) * 2], Dm[(ci * 128 + t) * 2 + 1]) for t in range(128)]
        dec = (lambda u: u) if isint else f32
        lv = Counter((dec(a), dec(b)) for a, b in lanes)
        key = f"item{ii} pos{ci} {m['form']} {m['kind']} M{m['M']} N{m['N']}{' sp' if m['sparse'] else ''}"
        o = dict(progress_hist=Counter((a, b) for a, b, *_ in prog).most_common(), bad_hist=Counter(x[2] for x in prog).most_common(6),
                 v0_hist=Counter(dec(x[3]) for x in prog).most_common(4), cta0_lane_values=[[str(k), v] for k, v in lv.most_common(8)],
                 cta0_lanes_v0=[dec(a) for a, _ in lanes], cta0_lanes_v1=[dec(b) for _, b in lanes], expect_total=m['expect'] * plan['nmma'])
        out[key] = o
        print(key, '| expect', o['expect_total'], '| progress(ladder slots,short slots)->CTAs', o['progress_hist'][:4], '| bad', o['bad_hist'][:4], '| v0', o['v0_hist'][:3])
        print('     CTA0 lanes (v0,v1)->count', o['cta0_lane_values'][:6])
json.dump(out, open('inspect_m32.json', 'w'), indent=1)
