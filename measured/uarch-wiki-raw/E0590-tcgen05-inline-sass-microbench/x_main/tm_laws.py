"""tm_laws.py <res_tm_*.json> : apply the TMEM LD/ST laws to every cell; print hits/misses (named).
Law (per warp, one warp per 32-lane quadrant): an op of shape S moving W lane-words (= TMEM 32-bit words) streams at
R_S lane-words/cy: 32x32b 64, 16x64b/16x128b/16x32bx2-half 32, 16x256b 16.  (PACK16BIT counts the 2x columns it touches.)
  LD latency (unloaded, nw=4)       = 18 + W / R_S                    (cycles, CS2R-to-consumer)
  LD/ST cy/op per warp (nw warps)   = max(issue_floor, (nw/4) * W / R_S)   issue_floor LD 5.5, ST 1 (nw=4)
  ST latency (STTM + FENCE.VIEW.ASYNC.T + dependent LDTM x1) = LD latency + 12"""
import sys, json
R = {'32x32b': 64, '16x64b': 32, '16x128b': 32, '16x32bx2': 32, '16x256b': 16}
LANES = {'32x32b': 32}
d = json.load(open(sys.argv[1]))
hits = miss = 0; misses = []
for o in d:
    if 'error' in o: continue
    sh = o['shape']; W = o['tmem_cols'] * LANES.get(sh, 16); t = W / R[sh]
    pred = {'ld_lat': 18 + t if o['nw'] == 4 else None,
            'ld_cy_per_op': max(5.5, o['nw'] / 4 * t), 'st_cy_per_op': max(1.0, o['nw'] / 4 * t),
            'st_lat': (18 + t + 12) if o['nw'] == 4 else None}
    for k, p in pred.items():
        if p is None: continue
        m = o[k]
        ok = abs(m - p) <= max(1.0, 0.05 * p)
        if ok: hits += 1
        else: miss += 1; misses.append((sh, o['num'], 'pk' if o['pack'] else '', o['nw'], k, m, round(p, 2)))
print(f'hits {hits} misses {miss}')
for x in misses: print('  MISS', x)
