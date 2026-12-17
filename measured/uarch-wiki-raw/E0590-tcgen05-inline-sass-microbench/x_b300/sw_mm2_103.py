"""sw_mm2_103.py coll103: E0580 sw_mm2.py on B300 (tc5x_b300_8): plain vs .A_REUSE.A_KEEP ladders for nvf4/mxf4 K=64/K=96 + bf16 control."""
import sys, json, statistics, struct; sys.path.insert(0, '<scratch>/mcp'); sys.path.insert(0, '.')
from kbrun import *; from cfglib import *; from kinds import KINDS
from sweep import lsq
from k103 import get_patched_cubin_gt
which = sys.argv[1]
ART, F0 = ('tc5x_b300_12', 'lat_o4_ss') if which == 'lat103' else ('tc5x_b300_8', 'mm2_o4_ss_plain')
P = json.load(open(ART + '.patches.json'))['all']
cub, sha = get_patched_cubin_gt(ART, F0, P['patch_id'], P['sha'], gpu_type='B300')
OUTNAME = which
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
elif which == 'coll103':
    for kind, form in (('nvf4', 'o4_ss'), ('mxf4', 'o2_ss')):
        base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
        for mod in ('plain', 'akeep'):
            for k96 in (False, True):
                for N in (32, 64, 128, 256):
                    cells.append((dict(form=form, kind=kind, mod=mod, k96=k96, M=128, N=N, nissue=1, expect_per_mma=96 if k96 else 64),
                                  f'mm2_{form}_{mod}', (fill, fill, fsf), row(idf(128, N) | ((1 << 31) if k96 else 0), 0, 1)))
    for N in (16, 64, 128):
        cells.append((dict(form='h_ss', kind='bf16', mod='akeep', k96=False, M=128, N=N, nissue=1, expect_per_mma=16), 'mm2_h_ss_akeep', bf, row(idesc_dense(128, N), 0, 1)))
elif which == 'multi103':
    # nissue warps (1, 2, 4) per CTA, each its own D (dstride = N columns) and mbarrier, all issuing K=64 / K=96 FP4 SS (and TS-free)
    for kind, form in (('nvf4', 'o4_ss'), ('mxf4', 'o2_ss')):
        base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
        for k96 in (False, True):
            for N in (32, 64, 128):
                for ni in (1, 2, 4):
                    if ni * N > 256: continue
                    cells.append((dict(form=form, kind=kind, mod='plain', k96=k96, M=128, N=N, nissue=ni, expect_per_mma=96 if k96 else 64),
                                  f'mm2_{form}_plain', (fill, fill, fsf), row(idf(128, N) | ((1 << 31) if k96 else 0), N, ni)))
            for ni in (1, 2, 4):
                N = 64
                cells.append((dict(form=form, kind=kind, mod='akeep', k96=k96, M=128, N=N, nissue=ni, expect_per_mma=96 if k96 else 64),
                              f'mm2_{form}_akeep', (fill, fill, fsf), row(idf(128, N) | ((1 << 31) if k96 else 0), N, ni)))
elif which == 'lat103':
    which = 'lat'
    for form, kind in (('o4_ss', 'nvf4'), ('o2_ss', 'mxf4'), ('o4_ts', 'nvf4'), ('h_ss', 'bf16')):
        base, idf, fill, fsf, exp, isint, bs = KINDS[kind]
        for k96 in ((False, True) if bs else (False,)):
            for N in (16, 64, 256):
                for probe in (0, N - 1):
                    cells.append((dict(form=form, kind=kind, k96=k96, M=128, N=N, probe=probe), f'lat_{form}', (fill, fill, fsf),
                                  row(idf(128, N) | ((1 << 31) if k96 else 0), 0, 1, probe=probe)))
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
    raw = run_batch(items[b0:b0 + 48], gpu_type='B300', label='mm2-' + which)
    json.dump(raw, open(f'raw_mm2_{OUTNAME}_{b0}.json', 'w'))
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
                o['v0_f32'] = struct.unpack('<f', struct.pack('<I', dmp[c * 4]))[0]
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
json.dump(dict(rows=out, sha=sha), open(f'res_mm2_{OUTNAME}.json', 'w'), indent=1)
for o in out: print(json.dumps(o))
