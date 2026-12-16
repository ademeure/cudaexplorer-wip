"""CPU-only re-analysis of existing E0589 raw outputs (no GPU):
 (F) per-warp fairness / finish order in gen/raw_mm2_multi_0.json (sw_mm2.py multi, tc5_mm2), per-warp rung arrays
 (T) the 14 two-CTA cells (x_misc2/raw/raw_two_0.json, raw_two_ak_0.json) re-derived as the slope of the rung medians.
writes res_existing.json"""
import sys, json, statistics, struct, os
SP = '<scratch>'
sys.path.insert(0, SP + '/mcp'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kbrun import fetch, u32s
from cfglib import idesc_dense
from sweep import lsq
from collections import OrderedDict, Counter
out = {}
# ---------------- (F) mm2 multi
LO, HI = 8 << 16, (256 >> 4) | (1 << 14)
cells = []
bf = (0x3f803f80, 0x3f803f80, 0x7f7f7f7f)
for form, MNs in (('h_ss', [(128, 16), (128, 32), (128, 64), (64, 16), (64, 32), (64, 64), (128, 128), (64, 128), (128, 256), (64, 256)]),
                  ('h_ts', [(128, 8), (128, 16), (128, 32), (128, 64), (64, 8), (64, 16), (64, 64), (128, 128)])):
    for M, N in MNs:
        for ni in (1, 2, 4):
            if ni * N > 256: continue
            cells.append((dict(form=form, M=M, N=N, nissue=ni), f'mm2_{form}_plain', bf))
groups = OrderedDict()
for meta, func, fills in cells: groups.setdefault((func, fills), []).append(meta)
metas = []
for k, cl in groups.items():
    for i in range(0, len(cl), 10): metas.append(cl[i:i + 10])
raw = json.load(open(SP + '/tc5/gen/raw_mm2_multi_0.json'))
assert len(raw['results']) == len(metas), (len(raw['results']), len(metas))
G = 148; xs = [32, 64, 128, 256]
fair = []
for grp, res in zip(metas, raw['results']):
    w = u32s(fetch(res['outputs'][1])); n = len(grp)
    for c, meta in enumerate(grp):
        ni = meta['nissue']
        if ni < 2: continue
        rec = dict(meta, src='gen/raw_mm2_multi_0.json')
        # per rung: per CTA: done (t2-t0) per warp, median over 3 reps; spread = max/min; order of finish
        spread, first_w, last_w, iss_ratio, done_w = [], [], [], [], [[[] for _ in range(ni)] for _ in range(4)]
        iss_w = [[[] for _ in range(ni)] for _ in range(4)]
        for b in range(G):
            for p in range(4):
                for r in range(3):
                    d = [w[256 * (b * n + c) + 64 * wp + 2 * (p * 4 + r) + 1] for wp in range(ni)]
                    i_ = [w[256 * (b * n + c) + 64 * wp + 2 * (p * 4 + r)] for wp in range(ni)]
                    for wp in range(ni): done_w[p][wp].append(d[wp]); iss_w[p][wp].append(i_[wp])
                    if p == 3:
                        spread.append(max(d) / min(d)); first_w.append(d.index(min(d))); last_w.append(d.index(max(d)))
        rec.update(rung_done_med_per_warp=[[statistics.median(done_w[p][wp]) for p in range(4)] for wp in range(ni)],
                   rung_issue_med_per_warp=[[statistics.median(iss_w[p][wp]) for p in range(4)] for wp in range(ni)],
                   last_rung_done_spread_max_over_min=dict(med=statistics.median(spread), max=max(spread)),
                   last_rung_first_finisher_hist=dict(Counter(first_w)), last_rung_last_finisher_hist=dict(Counter(last_w)),
                   ladder_mma=xs, n_samples=len(spread))
        fair.append(rec)
out['fairness_mm2_multi'] = fair
# ---------------- (T) two-CTA cells: slope of rung medians
def two_cells(which):
    cells = []
    LAD = (2, 4, 8, 16)
    if which == 'two':
        for want, grid in ((1, 148), (2, 296)):
            for N in (16, 64, 128, 256): cells.append((dict(form='h_ss', M=128, N=N, want=want, grid=grid), 'two_h_ss'))
            for N in (64, 256): cells.append((dict(form='h_ss', M=64, N=N, want=want, grid=grid), 'two_h_ss'))
            for N in (16, 64, 128): cells.append((dict(form='h_ts', M=128, N=N, want=want, grid=grid), 'two_h_ts'))
    else:
        for want, grid in ((1, 148), (2, 296)):
            for N in (16, 32, 64): cells.append((dict(form='h_ss_ak', M=128, N=N, want=want, grid=grid), 'two_h_ss_ak'))
            for N in (16, 64): cells.append((dict(form='h_ss_ak', M=64, N=N, want=want, grid=grid), 'two_h_ss_ak'))
    groups = OrderedDict()
    for meta, func in cells: groups.setdefault((func, meta['grid']), []).append(meta)
    ms = []
    for (func, grid), cl in groups.items():
        for i in range(0, len(cl), 6): ms.append((cl[i:i + 6], grid))
    return ms
two = []
for which, f in (('two', 'raw_two_0.json'), ('two_ak', 'raw_two_ak_0.json')):
    raw = json.load(open(SP + '/tc5/x_misc2/raw/' + f))
    ms = two_cells(which)
    assert len(ms) == len(raw['results'])
    for (grp, G2), res in zip(ms, raw['results']):
        w = u32s(fetch(res['outputs'][1])); n = len(grp)
        for c, meta in enumerate(grp):
            ys_all = []
            for b in range(G2):
                R = w[64 * (b * n + c): 64 * (b * n + c) + 64]
                ys_all.append([statistics.median([R[2 * (p * 4 + q) + 1] for q in range(3)]) for p in range(4)])
            med = [statistics.median(y[p] for y in ys_all) for p in range(4)]
            s, a, rr = lsq(xs, med)
            s2, a2, _ = lsq(xs[1:], med[1:])
            two.append(dict(meta, src='x_misc2/raw/' + f, rung_done_med=med, slope_of_rung_medians_per_cta=s,
                            per_SM=s / meta['want'], slope_3pt_64_256_per_cta=s2, per_SM_3pt=s2 / meta['want'],
                            last_rung_per_SM=med[3] * meta['want'] / 256 if meta['want'] == 2 else med[3] / 256))
out['two_cta_rung_median_slopes'] = two
json.dump(out, open('res_existing.json', 'w'), indent=1)
for r in fair:
    print(f"{r['form']} M{r['M']} N{r['N']} ni{r['nissue']} last-rung done/warp {[x[3] for x in r['rung_done_med_per_warp']]} issue/warp {[x[3] for x in r['rung_issue_med_per_warp']]} spread {r['last_rung_done_spread_max_over_min']} first {r['last_rung_first_finisher_hist']} last {r['last_rung_last_finisher_hist']}")
for t in two:
    print(f"{t['form']} M{t['M']} N{t['N']} want{t['want']} rungs {t['rung_done_med']} SM(4pt) {t['per_SM']:.3f} SM(3pt) {t['per_SM_3pt']:.3f}")
