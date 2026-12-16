"""CPU-only: mbarrier phase-desync audit of every multi-issuer ladder launch (E0590 mm2 ladder_kernel / cs_* kernels, E0591 p05 mm3).
Bug: every warp does phase ^= 1 after the clear block and after each rep, but only issuer warps (warp < nissue) commit to mbar[warp].
A warp that was a non-issuer in an odd number of earlier cfgs of the same launch (13 flips per cfg) waits on the wrong parity.
For each multi-issuer cell: predicted desynced warps, per-SM cy by (a) the published max-over-warps estimator, (b) warp 0 only
(warp 0 issues in every cfg, so it is never desynced), (c) synced warps only; last-rung finish spread; first finisher; t2-t1 per warp; for synced mm3 cells the per-sample
finish offsets of every warp vs warp 0 from the absolute SR_CLOCKLO stamps (start skew is 0 there)."""
import json, base64, zlib, statistics as st, sys
import numpy as np
from collections import OrderedDict, Counter
E = '<records>/wiki/experiments/E0590-tcgen05-inline-sass-microbench/'
P = '<scratch>/tc5/x_p05_issuers/'
def fetch(e):
    raw = base64.b64decode(e['data']); return zlib.decompress(raw) if e.get('encoding', '').startswith('zlib') else raw
def u32(e): return np.frombuffer(fetch(e), dtype='<u4').astype(np.int64)
def lsq(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
XS = [32, 64, 128, 256]
def analyse(src, launch, func, W, metas, stride, fl=13):
    """W: flat u32 res; metas: ordered cfg dicts with nissue; stride = words per (cta,cfg) row, warp block = stride//4."""
    G = len(W) // (stride * len(metas)); n = len(metas); blk = stride // 4
    X = W[:G * n * stride].reshape(G, n, 4, blk)
    nonis = [0, 0, 0, 0]; out = []
    for c, m in enumerate(metas):
        ni = m['nissue']
        if ni > 1:
            des = [(nonis[k] * fl) % 2 == 1 for k in range(ni)]
            iss = X[:, c, :ni, 0:32:2].reshape(G, ni, 4, 4)[:, :, :, :3]
            done = X[:, c, :ni, 1:32:2].reshape(G, ni, 4, 4)[:, :, :, :3]
            dmed = np.median(done, axis=3)
            syn = [k for k in range(ni) if not des[k]]
            pub = st.median([lsq(XS, dmed[b].max(0).tolist()) / ni for b in range(G)])
            w0 = st.median([lsq(XS, dmed[b, 0].tolist()) / ni for b in range(G)])
            sy = st.median([lsq(XS, dmed[b, syn].max(0).tolist()) / ni for b in range(G)])
            sp = done[:, :, 3, :].max(1) - done[:, :, 3, :].min(1)
            spr = [(int((done[:, :, p, :].max(1) - done[:, :, p, :].min(1)).min()), int((done[:, :, p, :].max(1) - done[:, :, p, :].min(1)).max())) for p in range(4)]
            first = Counter(done[:, :, 3, :].argmin(1).ravel().tolist())
            d21 = [int(np.median(done[:, k, 3] - iss[:, k, 3])) for k in range(ni)]
            # every desynced warp finishes before every synced warp, every CTA, every rung, every rep
            if any(des):
                dmax = done[:, [k for k in range(ni) if des[k]]].max(1); smin = done[:, syn].min(1)
                des_first_all = bool((dmax < smin).all())
            else:
                des_first_all = None
            order = None
            if blk == 128 and not any(des):   # mm3: absolute stamps t0 at [32+2j], t2 at [33+2j]; finish offsets vs warp 0 per sample
                T0 = X[:, c, :ni, 32:64:2].reshape(G, ni, 4, 4)[:, :, :, :3]; T2 = X[:, c, :ni, 33:64:2].reshape(G, ni, 4, 4)[:, :, :, :3]
                t2r = ((T2 - T0[:, 0:1] + 2 ** 31) % 2 ** 32) - 2 ** 31
                off = t2r - t2r[:, 0:1]
                order = {str(k): v for k, v in sorted(Counter(tuple(int(x) for x in off[b, :, p, r]) for b in range(G) for p in range(4) for r in range(3)).items())}
            out.append(dict(src=src, finish_offsets_vs_warp0_synced=order, launch=launch, func=func, pos=c, **{k: m[k] for k in m if k in ('form', 'mod', 'var', 'kind', 'k96', 'M', 'N', 'nissue', 'tag', 'astride', 'bstride', 'force')},
                            desync=''.join('D' if d else '.' for d in des), SM_pub=round(pub, 4), SM_w0=round(w0, 4), SM_syn=round(sy, 4),
                            spread_r256_min=int(sp.min()), spread_r256_med=float(np.median(sp)), spread_r256_max=int(sp.max()),
                            spread_minmax_per_rung=spr, n_distinct_cta_spread=int(len(set(np.median(sp, axis=1).tolist()))),
                            first_finisher_r256=dict(first), t2_minus_t1_r256=d21, desynced_finish_before_all_synced=des_first_all))
        for k in range(4):
            if k >= ni: nonis[k] += 1
    return out
rows = []
# (1) E0590 gen/raw_mm2_multi_0.json
cells = []
for form, MNs in (('h_ss', [(128, 16), (128, 32), (128, 64), (64, 16), (64, 32), (64, 64), (128, 128), (64, 128), (128, 256), (64, 256)]),
                  ('h_ts', [(128, 8), (128, 16), (128, 32), (128, 64), (64, 8), (64, 16), (64, 64), (128, 128)])):
    for M, N in MNs:
        for ni in (1, 2, 4):
            if ni * N > 256: continue
            cells.append((dict(form=form, M=M, N=N, nissue=ni), f'mm2_{form}_plain'))
g = OrderedDict()
for m, f in cells: g.setdefault(f, []).append(m)
L = [(f, cl[i:i + 10]) for f, cl in g.items() for i in range(0, len(cl), 10)]
raw = json.load(open(E + 'gen/raw_mm2_multi_0.json'))
for li, ((f, ms), res) in enumerate(zip(L, raw['results'])):
    assert res['kernels'][0]['function'] == f
    rows += analyse('E0590 gen/raw_mm2_multi_0.json', li, f, u32(res['outputs'][1]), ms, 256)
# (2) E0590 x_misc2/raw/raw_cs_0.json (cs_kk / cs_bb)
cells = []
def cs(var, M, N, ni, ast, bst): cells.append((dict(var=var, M=M, N=N, nissue=ni, astride=ast, bstride=bst), 'cs_' + var))
for N in (16, 64):
    for ni in (1, 2, 4):
        for ast in (0, 8192): cs('kk', 128, N, ni, ast, 0)
for ast in (0, 8192): cs('kk', 128, 128, 2, ast, 0)
for M, N, nis in ((128, 64, (1, 2, 4)), (128, 128, (2,)), (32, 64, (1, 2, 4)), (32, 256, (2, 4))):
    for ni in nis:
        for bst in (0, 8192): cs('bb', M, N, ni, 0, bst)
g = OrderedDict()
for m, f in cells: g.setdefault(f, []).append(m)
L = [(f, cl[i:i + 6]) for f, cl in g.items() for i in range(0, len(cl), 6)]
raw = json.load(open(E + 'x_misc2/raw/raw_cs_0.json'))
assert len(L) == len(raw['results'])
for li, ((f, ms), res) in enumerate(zip(L, raw['results'])):
    assert res['kernels'][0]['function'] == f, (res['kernels'][0]['function'], f)
    rows += analyse('E0590 x_misc2/raw/raw_cs_0.json', li, f, u32(res['outputs'][1]), ms, 256)
# (3) E0590 x_misc2/raw/raw_pred_0.json (cs_pkp / cs_pbp / cs_pbb1)
cells = []
def cp(var, M, N, ni, ast, bst, force=0): cells.append((dict(var=var, M=M, N=N, nissue=ni, astride=ast, bstride=bst, force=force), 'cs_' + var))
for N in (16, 64):
    for ni in (2, 4): cp('pkp', 128, N, ni, 8192, 0)
    cp('pkp', 128, N, 2, 8192, 0, force=1); cp('pkp', 128, N, 2, 8192, 0, force=2); cp('pkp', 128, N, 1, 0, 0, force=2)
for M, N in ((128, 64), (32, 64), (32, 256)):
    for ni in (2, 4): cp('pbp', M, N, ni, 0, 8192)
    cp('pbp', M, N, 1, 0, 0, force=2)
for M, N in ((128, 64), (32, 64)):
    for ni in (2, 4): cp('pbb1', M, N, ni, 0, 8192)
    cp('pbb1', M, N, 2, 0, 8192, force=2); cp('pbb1', M, N, 2, 0, 8192, force=1)
g = OrderedDict()
for m, f in cells: g.setdefault(f, []).append(m)
L = [(f, cl[i:i + 6]) for f, cl in g.items() for i in range(0, len(cl), 6)]
raw = json.load(open(E + 'x_misc2/raw/raw_pred_0.json'))
assert len(L) == len(raw['results']), (len(L), len(raw['results']))
for li, ((f, ms), res) in enumerate(zip(L, raw['results'])):
    assert res['kernels'][0]['function'] == f, (res['kernels'][0]['function'], f)
    rows += analyse('E0590 x_misc2/raw/raw_pred_0.json', li, f, u32(res['outputs'][1]), ms, 256)
# (4) E0590 x_misc2/raw/raw_b4_0.json: one cfg per launch -> no earlier cfg, no desync possible (checked: ncfg = 1)
raw = json.load(open(E + 'x_misc2/raw/raw_b4_0.json'))
b4_ncfg1 = len(raw['results'])
# (5) E0590 x_b300/raw_mm2_multi103_0.json
cells = []
for kind, form in (('nvf4', 'o4_ss'), ('mxf4', 'o2_ss')):
    for k96 in (False, True):
        for N in (32, 64, 128):
            for ni in (1, 2, 4):
                if ni * N > 256: continue
                cells.append((dict(form=form, kind=kind, mod='plain', k96=k96, M=128, N=N, nissue=ni), f'mm2_{form}_plain'))
        for ni in (1, 2, 4):
            cells.append((dict(form=form, kind=kind, mod='akeep', k96=k96, M=128, N=64, nissue=ni), f'mm2_{form}_akeep'))
g = OrderedDict()
for m, f in cells: g.setdefault(f, []).append(m)
L = [(f, cl[i:i + 10]) for f, cl in g.items() for i in range(0, len(cl), 10)]
raw = json.load(open(E + 'x_b300/raw_mm2_multi103_0.json'))
assert len(L) == len(raw['results']), (len(L), len(raw['results']))
for li, ((f, ms), res) in enumerate(zip(L, raw['results'])):
    assert res['kernels'][0]['function'] == f, (res['kernels'][0]['function'], f)
    rows += analyse('E0590 x_b300/raw_mm2_multi103_0.json', li, f, u32(res['outputs'][1]), ms, 256)
# (6) E0591 p05 raw/raw_p05_0.json (mm3), cfg rows from plan_p05.json
plan = json.load(open(P + 'plan_p05.json')); raw = json.load(open(P + 'raw/raw_p05_0.json'))
for it, res in zip(plan, raw['results']):
    outs = res.get('outputs') or []
    if not outs: continue
    for s in it['steps']:
        ms = [dict(c) for c in s['cells']]
        for m, r in zip(ms, s['rows']): assert m['nissue'] == r[12]
        rows += analyse('E0591 x_p05_issuers/raw/raw_p05_0.json', it['item'] + ':' + str(s['out_idx'][1]), s['func'], u32(outs[s['out_idx'][1]]), ms, 512)
summ = OrderedDict()
for r in rows:
    k = r['src']; d = summ.setdefault(k, dict(multi_cells=0, desync_cells=0, synced_cells=0, SM_pub_eq_w0=0, SM_pub_eq_syn=0,
                                              synced_spread_eq_2ni1=0, desync_first_all=0, max_abs_SM_pub_minus_w0=0.0))
    d['multi_cells'] += 1
    if 'D' in r['desync']:
        d['desync_cells'] += 1; d['desync_first_all'] += int(bool(r['desynced_finish_before_all_synced']))
    else:
        d['synced_cells'] += 1
        d['synced_spread_eq_2ni1'] += int(all(lo == hi == 2 * (r['nissue'] - 1) for lo, hi in r['spread_minmax_per_rung']))
    d['SM_pub_eq_w0'] += int(abs(r['SM_pub'] - r['SM_w0']) < 1e-9); d['SM_pub_eq_syn'] += int(abs(r['SM_pub'] - r['SM_syn']) < 1e-9)
    d['max_abs_SM_pub_minus_w0'] = max(d['max_abs_SM_pub_minus_w0'], abs(r['SM_pub'] - r['SM_w0']))
json.dump(dict(doc=__doc__, summary=summ, b4_launches_with_one_cfg=b4_ncfg1, cells=rows), open(sys.argv[1], 'w'), indent=1)
for k, v in summ.items(): print(k, v)
print('b4 launches (1 cfg each):', b4_ncfg1)
for r in rows:
    if 'D' in r['desync'] or r['SM_pub'] != r['SM_w0']:
        print(r['src'].split()[1][:22], r['func'], r.get('var', ''), r.get('kind', ''), r.get('k96', ''), r.get('mod', ''), 'M%d N%d ni%d' % (r['M'], r['N'], r['nissue']), r.get('tag', ''), r['desync'], 'SM', r['SM_pub'], r['SM_w0'], r['SM_syn'], 'spread', r['spread_r256_min'], r['spread_r256_med'], r['spread_r256_max'], 'ndist', r['n_distinct_cta_spread'], 'first', r['first_finisher_r256'], 't2-t1', r['t2_minus_t1_r256'], 'Dfirst', r['desynced_finish_before_all_synced'])
