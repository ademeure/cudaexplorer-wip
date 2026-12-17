"""cp_t.py: (4) UTCCP throughput / single-copy latency vs descriptor LBO/SBO/swizzle/start, existing tc5_cp build, 148 CTAs.
ladder: 1/2/4/8 iterations x 8 back-to-back copies (8..64 copies), 3 reps; slope over the CTA-median of rep-median 'done' times.
Saves raw_cp_t.json, res_cp_t.json (per cell: per-rung data, slope, icpt, resid, single latency)."""
import sys, json, statistics
sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
import numpy as np
from kbrun import *
from cfglib import sdesc
from sweep import lsq
import cp1
P = json.load(open('tc5_cp.patches.json'))['all']
SENT = 0x7fc0dead
GEOS = [dict(lbo=128, sbo=256), dict(lbo=2048, sbo=128), dict(lbo=0, sbo=0), dict(lbo=16, sbo=16), dict(lbo=4096, sbo=4096),
        dict(lbo=272, sbo=528, start=1040), dict(lbo=16, sbo=1024, swz=2), dict(lbo=16, sbo=512, swz=4), dict(lbo=16, sbo=256, swz=6),
        dict(lbo=16, sbo=1024, swz=1), dict(lbo=16, sbo=0, swz=2), dict(lbo=16, sbo=128, swz=2), dict(lbo=144, sbo=16, start=1040)]
SHAPES = ['128x256b', '128x128b', '4x256b', '32x128b_x4', '64x128b_0213', '128x256b_u4']
LAD = (1, 2, 4, 8)

def trow(g):
    lo, hi = sdesc(g['lbo'], g['sbo'], swizzle=g.get('swz', 0))
    return [lo, hi, g.get('start', 1024), 0, sum(x << (8 * i) for i, x in enumerate(LAD)), 3, 0, SENT, 1] + [0] * 7

if __name__ == '__main__':
    U = np.array([0xA0000000 | i for i in range(cp1.NW)], dtype='<u4')
    items, keys = [], []
    for sh in SHAPES:
        for g in GEOS:   # one geometry per item: a trapping geometry must not take the others down (first run lost all items)
            it = cp1.cp_item('cp_' + sh, [trow(g)], U, timeout=20.0)
            it['plan']['steps'][0]['grid'] = [148, 1, 1]
            it['outputs'][1]['spec'] = 'uint32;n=%d' % (64 * 148)
            items.append(it); keys.append((sh, g))
    from xrun import run_split
    raw = run_split(items, label='cp_t')
    json.dump(dict(keys=keys, geos=GEOS, raw=raw), open('raw_cp_t2.json', 'w'))
    out = []
    for (sh, g), res in zip(keys, raw.get('results', [])):
        if not res.get('ok') or not res.get('outputs'):
            out.append(dict(shape=sh, geo=g, error=str(res.get('error'))[:300])); print(out[-1]); continue
        w = u32s(fetch(res['outputs'][1])); n = 1
        for j in [0]:
            xs = [8 * x for x in LAD]
            per_cta_slope, per_cta_done, singles, issue = [], [], [], []
            for b in range(148):
                R = w[64 * (b * n + j): 64 * (b * n + j) + 64]
                ys = [statistics.median([R[2 * (p * 4 + r) + 1] for r in range(3)]) for p in range(4)]
                iss = [statistics.median([R[2 * (p * 4 + r)] for r in range(3)]) for p in range(4)]
                per_cta_done.append(ys); issue.append(iss); per_cta_slope.append(lsq(xs, ys)[0]); singles.append(R[57])
            rung = [statistics.median(d[p] for d in per_cta_done) for p in range(4)]
            rung_iss = [statistics.median(d[p] for d in issue) for p in range(4)]
            s, a, r = lsq(xs, rung)
            R0 = w[64 * j: 64 * j + 64]
            o = dict(shape=sh, geo=g, ladder_copies=xs, rung_done_med=rung, rung_issue_med=rung_iss,
                     rung_done_cta0_reps=[[R0[2 * (p * 4 + rr) + 1] for rr in range(3)] for p in range(4)],
                     cy_per_copy=s, icpt=a, resid=r, cy_cta_min=min(per_cta_slope), cy_cta_max=max(per_cta_slope),
                     issue_cy=lsq(xs, rung_iss)[0], single_done_med=statistics.median(singles), single_min=min(singles), single_max=max(singles))
            out.append(o)
            print(f"{sh:14s} {str(g):48s} cy/copy {s:7.3f} [{min(per_cta_slope):.3f},{max(per_cta_slope):.3f}] icpt {a:6.1f} res {r:4.1f} "
                  f"issue {o['issue_cy']:6.3f} single {o['single_done_med']} [{o['single_min']},{o['single_max']}]")
    json.dump(out, open('res_cp_t2.json', 'w'), indent=1)
