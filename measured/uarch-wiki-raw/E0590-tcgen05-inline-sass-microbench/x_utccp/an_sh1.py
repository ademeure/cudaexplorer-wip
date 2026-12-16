"""an_sh1.py: analysis of raw_sh1.json (sh1.py crashed in decode: uint32/-1 overflow). TMEM prefill = 0xC0000000|lane<<16|col.
Per cell: decode (src lane, src col); compare to identity; describe the moved region. -> res_sh1.json"""
import sys, json, statistics
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
import numpy as np
from kbrun import u32s, fetch
from sweep import lsq
LAD = (1, 2, 4, 8)
K = json.load(open('raw_sh1.json')); keys, raw = K['keys'], K['raw']
def decode(D):
    D = D.astype(np.int64)
    m = (D & 0xF0000000) == 0xC0000000
    sl = np.where(m, (D >> 16) & 0xfff, -1); sc = np.where(m, D & 0xffff, -1)
    return m, sl, sc
out = []; dumps = {}
for i, ((kind, func, dst, n), res) in enumerate(zip(keys, raw['results'])):
    o = dict(item=i, kind=kind, func=func, dst=hex(dst), dst_lane=dst >> 16, dst_col=dst & 0xffff, n=n)
    if not res.get('ok') or not res.get('outputs'):
        o['error'] = str(res.get('error'))[:400]; out.append(o); print(json.dumps(o)); continue
    R = u32s(fetch(res['outputs'][1])); D = np.array(u32s(fetch(res['outputs'][2])), dtype=np.uint32).reshape(128, 512)
    dumps[str(i)] = D
    m, sl, sc = decode(D)
    L = np.arange(128)[:, None]; Cc = np.arange(512)[None, :]
    same = m & (sl == L) & (sc == Cc); ch = ~same
    o['single_issue'] = R[56]; o['single_done'] = R[57]; o['n_changed'] = int(ch.sum())
    if ch.any():
        cl = np.where(ch.any(axis=1))[0]; cc = np.where(ch.any(axis=0))[0]
        o['changed_lanes'] = [int(cl.min()), int(cl.max()), len(cl)]; o['changed_cols'] = [int(cc.min()), int(cc.max()), len(cc)]
        dl = (sl - L)[ch & m]; dc = (sc - Cc)[ch & m]
        o['lane_disp(src-dst)'] = {str(int(a)): int(b) for a, b in zip(*np.unique(dl, return_counts=True))}
        o['col_disp(src-dst)'] = {str(int(a)): int(b) for a, b in zip(*np.unique(dc, return_counts=True))}
        o['non_pattern'] = int((ch & ~m).sum())
        o['non_pattern_vals'] = [hex(int(x)) for x in np.unique(D[ch & ~m])[:8]]
        c0 = int(cc.min())
        o['col_c0'] = c0
        o['c0_src_lanes0_3'] = [[int(sl[l, c0]), int(sc[l, c0])] for l in range(4)]
        o['c0_src_lanes30_34'] = [[int(sl[l, c0]), int(sc[l, c0])] for l in range(30, 35)]
        o['c0_src_lanes62_66'] = [[int(sl[l, c0]), int(sc[l, c0])] for l in range(62, 67)]
        o['c0_src_lanes94_98'] = [[int(sl[l, c0]), int(sc[l, c0])] for l in range(94, 99)]
        o['c0_src_lanes124_127'] = [[int(sl[l, c0]), int(sc[l, c0])] for l in range(124, 128)]
        # per-lane source lane for col c0 (compact)
        o['c0_src_lane_all'] = [int(x) for x in sl[:, c0]]
        o['lane127_vals_c0_c0p3'] = [hex(int(x)) for x in D[127, c0:c0 + 4]]
    if kind == 'time':
        xs = [8 * x for x in LAD]; per = []
        for b in range(148):
            Rb = R[64 * b: 64 * b + 64]
            ys = [statistics.median([Rb[2 * (p * 4 + r) + 1] for r in range(3)]) for p in range(4)]
            iss = [statistics.median([Rb[2 * (p * 4 + r)] for r in range(3)]) for p in range(4)]
            per.append((ys, iss, Rb[57], lsq(xs, ys)[0]))
        rung = [statistics.median(p[0][k] for p in per) for k in range(4)]
        rung_iss = [statistics.median(p[1][k] for p in per) for k in range(4)]
        s, a, r = lsq(xs, rung)
        o.update(ladder_shifts=xs, rung_done_med=rung, rung_issue_med=rung_iss, cy_per_shift=s, icpt=a, resid=r,
                 issue_slope=lsq(xs, rung_iss)[0], cy_cta_min=min(p[3] for p in per), cy_cta_max=max(p[3] for p in per),
                 single_done_med=statistics.median(p[2] for p in per),
                 rung_done_cta0_reps=[[R[2 * (p * 4 + rr) + 1] for rr in range(3)] for p in range(4)],
                 rung_issue_cta0_reps=[[R[2 * (p * 4 + rr)] for rr in range(3)] for p in range(4)])
    out.append(o)
    print(json.dumps({k: v for k, v in o.items() if k not in ('c0_src_lane_all',)})[:900])
np.savez_compressed('maps_sh1.npz', **dumps)
json.dump(out, open('res_sh1.json', 'w'), indent=1)
