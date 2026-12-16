import sys, json, statistics; sys.path.insert(0, '../../mcp'); sys.path.insert(0, '.')
from kbrun import *; from cfglib import *; from kinds import KINDS
from sweep import lsq
P = json.load(open('tc5_mm2.patches.json'))['all']
cub = get_patched_cubin('tc5_mm2', 'mm2_h_ss_plain', P['patch_id'], P['sha'])[0]
which = sys.argv[1]
LO, HI = 8 << 16, (256 >> 4) | (1 << 14)
def row(idesc, dstride, nissue, ladder=(2, 4, 8, 16), nreps=3, at=384, d_rel=0, probe=0, sent=0x7fc0dead, iters_clr=1):
    lad = sum((x & 0xff) << (8 * i) for i, x in enumerate(ladder))
    return [idesc, 0, LO, HI, 48 * 1024, LO, HI, d_rel, at, 256, 320, dstride, nissue, lad, nreps if which != 'lat' else sent, iters_clr if which != 'lat' else probe]
cells = []   # (meta, func, fills, row)
bf = (0x3f803f80, 0x3f803f80, 0x7f7f7f7f)
if which == 'multi':
    for form, MNs in (('h_ss', [(128, 16), (128, 32), (128, 64), (64, 16), (64, 32), (64, 64), (128, 128), (64, 128), (128, 256), (64, 256)]),
                      ('h_ts', [(128, 8), (128, 16), (128, 32), (128, 64), (64, 8), (64, 16), (64, 64), (128, 128)])):
        for M, N in MNs:
            for ni in (1, 2, 4):
                if ni * N > 256: continue
                cells.append((dict(form=form, M=M, N=N, nissue=ni), f'mm2_{form}_plain', bf, row(idesc_dense(M, N), N, ni)))
elif which == 'coll':
    for mod in ('plain', 'akeep', 'alast'):
        for M, N in ((128, 8), (128, 16), (128, 32), (128, 64), (128, 128), (64, 8), (64, 16), (64, 32), (64, 64)):
            cells.append((dict(form='h_ss', mod=mod, M=M, N=N, nissue=1), f'mm2_h_ss_{mod}', bf, row(idesc_dense(M, N), 0, 1)))
    for mod in ('plain', 'bkeep'):
        for M, N in ((32, 64), (32, 128), (32, 256), (64, 64), (64, 128), (64, 256), (128, 64), (128, 128), (128, 256)):
            cells.append((dict(form='hws_ss', mod=mod, M=M, N=N, nissue=1), f'mm2_hws_ss_{mod}', bf, row(idesc_dense(M, N), 0, 1)))
elif which == 'lat':
    for form, kind in (('h_ss', 'bf16'), ('h_ts', 'bf16'), ('q_ss', 'e4m3'), ('i_ss', 's8'), ('qs_ss', 'mxf8'), ('o4_ss', 'nvf4')):
        base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
        MNs = [(128, 16), (128, 64), (128, 128), (128, 256)] + ([] if bs else [(64, 16), (64, 128), (64, 256)])
        for M, N in MNs:
            for probe in (0, N - 1):
                cells.append((dict(form=form, kind=kind, M=M, N=N, probe=probe), f'lat_{form}', (fill, fill, fsf), row(idf(M, N), 0, 1, probe=probe)))
items, metas = [], []
from collections import OrderedDict
groups = OrderedDict()
for meta, func, fills, r in cells: groups.setdefault((func, fills), []).append((meta, r))
G = 148
for (func, fills), cl in groups.items():
    for i in range(0, len(cl), 10):
        grp = cl[i:i + 10]
        flat = [w for _, r in grp for w in r]
        nres = (256 if which != 'lat' else 4 * 8) * len(grp) * G
        it = item(cub, func, flat, len(grp), list(fills), grid=G, timeout=20.0, res_words=nres, dump_words=4 * len(grp))
        items.append(it); metas.append(grp)
print('items', len(items), 'cells', len(cells), file=sys.stderr)
out = []
for b0 in range(0, len(items), 48):
    raw = run_batch(items[b0:b0 + 48], label='mm2-' + which)
    json.dump(raw, open(f'raw_mm2_{which}_{b0}.json', 'w'))
    for grp, res in zip(metas[b0:b0 + 48], raw.get('results', [])):
        if not res.get('ok') or not res.get('outputs'):
            for meta, _ in grp: o = dict(meta); o['error'] = str(res.get('error'))[:150]; out.append(o)
            continue
        w = u32s(fetch(res['outputs'][1])); dmp = u32s(fetch(res['outputs'][2]))
        n = len(grp)
        for c, (meta, r) in enumerate(grp):
            o = dict(meta)
            if which != 'lat':
                lad = [(r[13] >> (8 * p)) & 0xff for p in range(4)]; ni = r[12]
                per_cta_tp, per_warp, ymaxs = [], [], []
                for b in range(G):
                    tmax = []
                    for wp in range(ni):
                        R = w[256 * (b * n + c) + 64 * wp: 256 * (b * n + c) + 64 * wp + 64]
                        xs = [16 * l for l in lad]; ys = [statistics.median([R[2 * (p * 4 + rr) + 1] for rr in range(3)]) for p in range(4)]
                        s, a, res_ = lsq(xs, ys); per_warp.append(s)
                        tmax.append(ys)
                    # SM throughput: ni * nmma / max over warps (per ladder point) -> slope
                    ymax = [max(t[p] for t in tmax) for p in range(4)]; ymaxs.append(ymax)
                    s, a, res_ = lsq([16 * l for l in lad], ymax); per_cta_tp.append(s / ni)
                o.update(cy_per_mma_SM=statistics.median(per_cta_tp), cy_per_mma_SM_rng=(min(per_cta_tp), max(per_cta_tp)),
                         cy_per_mma_warp=statistics.median(per_warp), v0=dmp[c * 4],
                         ladder_mma=[16 * l for l in lad], rung_ymax_med=[statistics.median(y[p] for y in ymaxs) for p in range(4)])
            else:
                firsts, bars, polls = [], [], []
                for b in range(G):
                    for k in range(8):
                        R = w[4 * (b * n * 8 + c * 8 + k): 4 * (b * n * 8 + c * 8 + k) + 4]
                        if k >= 2: firsts.append(R[0]); bars.append(R[1]); polls.append(R[2])
                o.update(first_visible=statistics.median(firsts), fv_p5_p95=(sorted(firsts)[len(firsts) // 20], sorted(firsts)[19 * len(firsts) // 20]),
                         commit_wait=statistics.median(bars), polls=statistics.median(polls))
            out.append(o)
json.dump(out, open(f'res_mm2_{which}.json', 'w'), indent=1)
for o in out: print(json.dumps(o))
